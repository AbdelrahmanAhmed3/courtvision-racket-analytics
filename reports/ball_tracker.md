# Ball Tracker

## WASB against TrackNet on the labelled rallies (2026-11-08)

Part of #61. [WASB](https://github.com/nttcom/WASB-SBDT), by NTT, works like
TrackNet: it reads three frames in a row and paints a heat map of where the ball
is. It paints one for each of the three frames, with a small HRNet (1.5 million
weights). Its code and the weights linked from it are MIT-licensed; TrackNet has no
licence. It ran as downloaded, with the weights trained on tennis and no padel
training.

Same 10 labelled rallies of the Agustin Tapia compilation (138 impacts, 67 bounces,
47 wall rebounds), same players and same event code: only the ball changes.
Produced by `scripts/compare_ball_trackers.py`, then
`scripts/train_event_classifier.py --size wasb` for the events.

### The ball

| | TrackNet | WASB (tennis) |
| --- | --- | --- |
| Ball found during rallies | 66 % | 70 % |
| Bounces: ball within 15 px of the labelled position | 34 of 67 | 44 of 67 |
| Wall rebounds: ball within 15 px | 35 of 47 | 35 of 47 |
| Median distance where found, bounces / wall rebounds | 2.7 / 3.2 px | 3.9 / 4.6 px |
| Events with a candidate within ±2 frames | 188 of 252 (**0.75**) | 201 of 252 (**0.80**) |
| ... impacts / bounces / wall rebounds | 103 / 48 / 37 | 114 / 53 / 34 |

WASB runs at about 40 frames a second on an Apple M4.

### Events, scored as before

±2 frames; each rally is scored by a model trained on the other half of the rallies.

| Method | Ball | Impact P / R | Bounce P / R | Wall rebound P / R |
| --- | --- | --- | --- | --- |
| Logistic regression (ships) | TrackNet | 0.44 / 0.38 | 0.30 / 0.33 | **0.24 / 0.51** |
| Logistic regression | WASB | 0.50 / 0.43 | 0.34 / **0.46** | 0.19 / 0.21 |
| Boosted trees | TrackNet | 0.42 / 0.36 | **0.62** / 0.22 | 0.22 / 0.17 |
| Boosted trees | WASB | **0.63 / 0.62** | 0.54 / 0.42 | 0.26 / 0.13 |

| | TrackNet | WASB |
| --- | --- | --- |
| Hitter of the impacts found (logistic regression) | 34 of 52 (0.65) | **51 of 59 (0.86)** |
| Rallies found | 10 of 10 | 10 of 10 |
| Rally start error, median | 0.20 s | **0.02 s** |

- **A better ball lifts every step after it.** With no change to the event code,
  more impacts are found and more of them are right, and the hitter is right 86 % of
  the time instead of 65 %.
- **Boosted trees gain the most:** 62 % of impacts found, 63 % of them real. The
  candidates are also cleaner: 151 of them are not an event, against 281 with
  TrackNet, so the classifier has less noise to sort out.
- **Wall rebounds get worse:** recall falls from 0.51 to 0.21 with the model that
  ships. The candidates still cover nearly as many (34 against 37), so the drop is
  in telling them apart. Tennis has no walls; padel training should show whether
  that is the reason.
- **Slightly less precise where it finds the ball:** 3.9 px from the labelled
  bounce against 2.7 px, about half a ball's width. WASB reads frames at 512 × 288,
  TrackNet at 640 × 360.
- **How far to trust this:** 10 rallies from one video, and the event features were
  designed on TrackNet's tracks, which if anything favours TrackNet. A few points
  either way are noise; the gains in impacts and hitters are not.

### Reproducing

TrackNet's ball comes from the cache of `scripts/predict_shot_events.py`. WASB's
weights download to `~/.cache/courtvision/` on first use.

## The pipeline uses WASB (2026-11-08)

Part of #61. The app and `scripts/run_full_pipeline.py` now track the ball with WASB,
on by default (`--no-ball` skips it). The network is copied into
`src/courtvision/detectors/wasb_hrnet.py` with its MIT notices; the tennis weights
(6 MB) download on first use and are checked against their SHA-256. On the first
rally, the copy gives the same ball as WASB's own file on all 280 frames.

The event model that ships (`analytics/ball_events_model.json`) is retrained on WASB's
candidates from all 10 rallies, so the scores above for logistic regression with
WASB are the ones the pipeline gets: impacts 0.50 / 0.43, the hitter right 86 % of
the time.

On the Qatar Major clip, with the same six court points:

| | TrackNet | WASB |
| --- | --- | --- |
| Shots | 12 | 11 |
| Same team twice in a row | 4 | 4 |
| Bounces / impacts / wall rebounds marked | 16 / 12 / 8 | 16 / 11 / **19** |

- **Wall rebounds are now over-reported** on this clip: 19 in a 12-second rally. On the
  labelled rallies only 1 in 5 reported wall rebounds is real (precision 0.19), so most
  of these are false. Shots don't use them, but a rally ends at its last ball event of
  any kind, so a false one can stretch a rally's end; the rally scores above include
  that.

### Next

- **Steady the ball between frames.** WASB's full method adds a tracking step that
  picks, on each frame, the spot that fits the ball's motion; the adapter takes the
  strongest spot. Its one-frame jumps looked like the source of the false wall
  rebounds; they turned out not to be (next section).
- **Fine-tune WASB on padel,** which needs padel frames with the ball labelled on every
  frame. The PadelTracker100 labels refer to clips that are not public, so the first
  padel labels will be our own.

## Wall rebounds switched off (2026-11-11)

#74. The event model no longer answers "wall rebound". Wall rebounds stay in the labels, but candidates take the label of the nearest impact or bounce only.

### Why

On the labelled rallies, with the logistic regression that shipped:

| | TrackNet | WASB |
| --- | --- | --- |
| Wall rebounds reported | 99 | 54 |
| ... really wall rebounds | 25 | 10 |
| ... really hits | 22 | 20 |
| ... really nothing | 45 | 21 |
| One-frame jumps of the ball during the rallies | 92 | 20 |

- **TrackNet wasn't better at walls.** It found more of them (51 % against 21 %) only
  because it answered "wall" almost twice as often. Either way, 3 or 4 in 5 of the
  wall rebounds reported were wrong.
- **Not WASB's jumps,** the guess above: WASB jumps a quarter as often as TrackNet, and
  only 4 of its 21 false wall rebounds are within 3 frames of a jump.
- **Not fixable with a confidence bar:** real and false wall rebounds get the same
  confidence (median 0.54 against 0.56), so precision stays near 0.18 at any bar.
- **The likely reasons.** From a high camera, a ball turning off the back glass and one
  bouncing on the floor next to it make the same shape on screen; what tells them
  apart is the ball's height, which isn't measured yet. And players often hit the ball
  just after it leaves the glass, so a wall rebound and a hit are a few frames apart.
  There are also only 47 labelled wall rebounds to learn from.

### Without wall rebounds

Each rally scored by a model trained on the other half, ±2 frames:

| Logistic regression (ships) | Impact P / R | Bounce P / R | Hitter right |
| --- | --- | --- | --- |
| With wall rebounds | 0.50 / 0.43 | 0.34 / 0.46 | 86 % |
| Without | 0.49 / **0.50** | 0.34 / **0.51** | **88 %** |

Rallies are unchanged: 10 of 10, start within 0.02 s and end within 0.12 s (median).
Boosted trees without wall rebounds: impacts 0.62 / 0.63, bounces 0.56 / 0.37 (#75).

On the Qatar Major clip, same six court points:

| | TrackNet | WASB, with walls | WASB, without |
| --- | --- | --- | --- |
| Shots | 12 | 11 | 12 |
| Same team twice in a row | 4 | 4 | 4 |
| Bounces / impacts / wall rebounds | 16 / 12 / 8 | 16 / 11 / 19 | 19 / 12 / – |

Some of the candidates that were called wall rebounds are now called bounces (16 → 19).
Bounce precision is 0.34, so most extra bounces are probably false too. A shot uses
only the first bounce after its hit: it is recorded as the shot's bounce, and ends the
speed measurement when no next hit is found.

Wall rebounds come back with the ball's height (#72, #73).

## Boosted trees: better on the labelled rallies, not on Qatar (2026-11-15)

#75, part of #52. On the labelled rallies, boosted trees found more impacts than
logistic regression, and more of the ones they reported were real. On the Qatar clip,
the one other event we checked, they reported far too many. Logistic regression keeps
shipping.

### On the labelled rallies

Each rally scored by a model that never saw it, ±2 frames:

| Split | Model | Impact P / R | Bounce P / R | Hitter right |
| --- | --- | --- | --- | --- |
| Halves | Logistic regression | 0.49 / 0.50 | 0.34 / 0.51 | 61 / 69 = 88 % |
| Halves | Boosted trees | **0.62 / 0.63** | **0.56** / 0.37 | 77 / 87 = 89 % |
| One rally at a time | Logistic regression | 0.49 / 0.51 | 0.32 / 0.52 | – |
| One rally at a time | Boosted trees | **0.65 / 0.62** | **0.64** / 0.43 | 75 / 85 = 88 % |

- **Every split agreed.** The trees also won on six more splits tried by hand (first
  five rallies against the last five, and five random halvings), with impact F1 0.56 to
  0.64 against 0.41 to 0.53.
- **Rallies ended early.** With the trees they ended within 0.50 s instead of 0.12 s
  (median), and early on average (−1.1 s). A rally ends at its last event, often the
  ball's last bounce, and the trees missed more of those (recall 0.37).

### On the Qatar Major clip

The author counted 12 shots in its one rally:

| | Logistic regression | Boosted trees |
| --- | --- | --- |
| Shots (12 counted by hand) | 12 | 17 |
| Same team twice in a row | 4 of 11 pairs | 7 of 16 pairs |
| Rally | 14.1 s, from frame 21 | 14.6 s, from frame 6 |

Looking at the frames where the two models disagree:

- **False hits from the trees.** They call the server's bounce before the serve a hit
  (frame 6, which also starts the rally too early). They call another while the ball
  is over the net (frame 69).
- **Mistakes both models make.** Both count the serve twice, three frames apart. The
  second time the ball has passed the server's partner at the net, so the hitter, the
  player nearest the ball, is the partner. Both also count one volley twice.

So logistic regression's 12 aren't 12 right hits either: it reports some false ones
and misses about as many real ones.

### Why the labelled score didn't carry over

- **One video.** All 10 labelled rallies come from one video. Halves, or one rally at
  a time, test the model on rallies it never saw, not on a video it never saw. The
  trees, 450 small trees against one weight per input for each event, have more room
  to learn details of that video that don't hold elsewhere. That is likely, not
  measured.
- **Before the serve.** Training only uses candidates inside the labelled rallies, but
  the pipeline asks about every moment of the clip. Neither model has seen a bounce
  before a serve.

### Kept from this work

- **`--split rallies`** scores one rally at a time.
- **CI installs the train extra,** so the test that the NumPy model answers exactly as
  scikit-learn now runs on every pull request. It was skipped before.
- **The trees' export to JSON and NumPy** gives exactly scikit-learn's answers, takes
  178 KB, and runs 1,000 candidates in 17 ms. It is in commit 3c8f8e4 (PR #82), to
  bring back if a second labelled clip shows the trees winning there too.

### Reproducing

```bash
L=evaluation/labels/BEST-OF-AGUSTIN-TAPIA-RED-BULL-OUT-THE-COURT.json
python scripts/train_event_classifier.py --labels $L --size wasb
python scripts/train_event_classifier.py --labels $L --size wasb --split rallies
```

### Next

- **Label the Qatar clip's 12 hits** with `scripts/label_clip.py`: a test from another
  event, and more to train on.
- **Train on candidates outside the rallies too,** before the serve and after the
  point, as "none".
- **#52: two hits a few frames apart are one hit.** Nobody hits twice in a tenth of a
  second, so keeping only the first would remove the doubled serve and volley.

## One hit, found twice, counts once (2026-11-16)

#83, part of #52. The event model often reports one hit twice, a few frames apart:
on the Qatar clip it counted the serve twice and gave the copy to the server's
partner. Real hits are never that close. On the labelled rallies they are at least
0.32 s apart, and the ball cannot go from one racket to another faster. So impacts
within 0.2 s of the one before now count as one, in the pipeline and in the training
script's scores. Bounces are left alone: merging them lifted their F1 only from 0.40
to 0.41 and lost some real ones.

The Qatar clip is now hand-labelled too (12 impacts, `evaluation/labels/`), so it
tests the model on another event, scored like the labelled rallies.

### Which copy to keep

Impact precision / recall at ±2 frames. On the Tapia rallies each rally is scored by
a model that never saw it. On Qatar, the shipped model, trained on all ten Tapia
rallies, is scored on its rally:

| Keep | Tapia, halves | Tapia, one rally at a time | Qatar |
| --- | --- | --- | --- |
| Both (before) | 0.49 / 0.50 | 0.49 / 0.51 | 0.50 / 0.50 |
| The first | 0.50 / 0.46 | 0.50 / 0.46 | 0.60 / 0.50 |
| The last | 0.54 / 0.49 | 0.56 / 0.51 | 0.40 / 0.33 |
| **The one the model is surest of** | **0.54 / 0.49** | **0.54 / 0.49** | **0.60 / 0.50** |

The first and the last each win on one video and lose on the other. On Tapia the
extra copy tends to come a few frames before the hit, and on Qatar a few frames
after it. Keeping the
copy the model is surest of is close to the best on both, so that is what ships.
When it is equally sure of both, the first is kept.

Hitters stay as good: 88 % of the found impacts on Tapia (59 of 67), and all 6 on
Qatar, where the serve now goes to the server again. Rallies barely move: one start
on Tapia moves 0.12 s later. On the Qatar clip the pipeline now reports 10 shots
instead of 12, and the same team hitting twice drops from 4 of 11 pairs to 2 of 8.

### The trees were better on Qatar after all

The hand labels show that matching the count of 12 was not the same as being right:

| Qatar, scored against the labels | Real hits found | False hits | Precision / recall | Hitter |
| --- | --- | --- | --- | --- |
| Logistic regression (ships) | 6 of 12 | 6 | 0.50 / 0.50 | 6 of 6 |
| Logistic regression, close hits merged | 6 of 12 | 4 | 0.60 / 0.50 | 6 of 6 |
| Boosted trees, close hits merged | 10 of 12 | 5 | 0.67 / 0.83 | 10 of 10 |

Logistic regression's 12 shots included 6 false ones: the copies of the serve and
of a volley, a wall rebound and a bounce called hits, and two real hits placed 3 and
4 frames off. It missed 6 real ones. The trees found 19 hits on the rally, and the
merge removed 4 of them as copies. With the merge, the trees also lead
on the Tapia rallies: 0.67 / 0.61 (halves) and 0.72 / 0.61 (one rally at a time).

These scores only count the labelled rally, from the serve on. The trees' other
mistake on Qatar, calling the server's bounce before the serve a hit (frame 6), is
not scored, and it still starts the rally too early. Switching to the trees needs
that fixed or measured first.

### Reproducing

```bash
T=evaluation/labels/BEST-OF-AGUSTIN-TAPIA-RED-BULL-OUT-THE-COURT.json
Q=evaluation/labels/youtube_gFl3ADnFRtc_15s.json
python scripts/predict_shot_events.py --labels $Q --video data/raw/youtube_gFl3ADnFRtc_15s.mp4
python scripts/compare_ball_trackers.py --labels $Q --video data/raw/youtube_gFl3ADnFRtc_15s.mp4
python scripts/train_event_classifier.py --labels $T --size wasb --test-labels $Q
python scripts/train_event_classifier.py --labels $T --size wasb --split rallies
```

### Next

- **Bring the boosted trees back,** with the merge, and measure the rally start on
  Qatar: the bounce before the serve must not become a hit.
- **Train on candidates outside the rallies too,** before the serve and after the
  point, as "none". That is the likely fix for the pre-serve hit.

## Boosted trees ship, trained on the moments outside the rallies (2026-11-17)

#85, part of #52. Until now the event models trained, and were scored, only on the
candidates inside the labelled rallies. The pipeline sees everything, though: the
server bouncing the ball before the serve, and the ball after the point. Those moments
are now in the training data, every candidate there marked "none" (59 of them on
Tapia, against 358 inside the rallies). They are also in the scores, so a hit reported
before the serve or after the point now counts against a model.

### Scored on whole segments, logistic regression looked better than it was

On Tapia, logistic regression reports 17 to 21 hits outside the rallies, all of them
false, and its rally ends are off by a median 2.2 to 2.3 s instead of the 0.12 s
reported before. That 0.12 s was measured without the moments outside the rallies.

Every Tapia rally is scored by a model that never saw it, with close hits merged:

| | Impacts P/R (halves) | Impacts P/R (one rally at a time) | Hits outside the rallies | Hitter (halves) | Rallies found | Start / end error, median (halves) |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression, trained inside the rallies (shipped before) | 0.54 / 0.49 | 0.54 / 0.49 | 21 / 17 | 88 % | 10 of 10 | 0.30 s / 2.34 s |
| Trees, trained inside the rallies | 0.67 / 0.61 | 0.72 / 0.61 | 7 / 9 | 88 % | 10 of 10 | 0.50 s / 1.64 s |
| **Trees, trained on the moments outside too (ships)** | **0.69 / 0.54** | **0.71 / 0.54** | **1 / 1** | **85 %** | **9 of 10** | **0.00 s / 0.68 s** |

Logistic regression could not learn the moments outside the rallies: trained on them,
it still reported 14 to 16 hits there and found fewer real ones. The trees learned
them, but became more cautious: they find fewer real hits than before (recall 0.61 →
0.54). They also miss one 5-second rally, where they found only one hit and a rally
needs two. One rally at a time, their hitter is right 91 % of the time.

### The rule set beforehand, and what happened on Qatar

How to use the moments outside the rallies was chosen on Tapia alone, so that the Qatar
clip stayed a fair test. The rule, fixed in advance, was the best impact F1 with at
most 2 hits outside the rallies and rally starts within 0.1 s. Of six variants (only
before the serve, or both; at weight 0.25, 0.5 or 1), only "both, at full weight"
passed.

Then Qatar, once, through the pipeline, against the hand labels:

| Qatar clip | Shots (12 by hand) | Real hits | False hits | Rally (labelled frames 21–449) | Same team twice |
| --- | --- | --- | --- | --- | --- |
| Logistic regression, close hits merged (before) | 10 | 6 | 4 | 21–444 | 2 places |
| **Trees, trained on the moments outside too (ships)** | **10** | **6** | **4** | **24–378** | **3 places** |

#85 asked the trees to find **more** of Qatar's hits than logistic regression; they find
the **same** number. The author chose to ship them anyway: they tie on the clip from
another event, and on the ten Tapia rallies they are far better, with almost no hits
outside the rallies and rally ends within 0.7 s instead of 2.3 s. The bar was lowered
from "more hits" to "no fewer", and this is where that is written down.

What is worse on Qatar:

- **The serve is found 3 frames late** (frame 24), when the ball has passed the
  server's partner. So the serve is given to the partner, and it counts as a miss at
  ±2 frames.
- **The rally ends 2.4 s early.** The trees find nothing after frame 378; the last hit
  is at 400 and the rally is labelled to frame 449.
- **The merge picked the wrong copy once.** The trees were equally sure of frames 73 and
  77, and the earlier one was kept. The hit is at 78.

Qatar has now been used for two decisions (#83 and this one), so it is no longer a
clean test. The next clips from other cameras, such as the author's own phone footage,
are the real check, and they could reverse this.

### Reproducing

```bash
T=evaluation/labels/BEST-OF-AGUSTIN-TAPIA-RED-BULL-OUT-THE-COURT.json
Q=evaluation/labels/youtube_gFl3ADnFRtc_15s.json
python scripts/train_event_classifier.py --labels $T --size wasb --test-labels $Q \
    --save-model src/courtvision/analytics/ball_events_model.json
python scripts/train_event_classifier.py --labels $T --size wasb --split rallies
```

The pipeline run on Qatar uses the clip's six court points from the app
(`--calibration`), and its `ball_events.csv` is scored with `scripts/score_events.py`.

## A phone on the back glass: first scores (2026-11-22)

#90. The first clips from another camera: the author's phone, stuck on the outside of
the near back glass, 1080p at 30 fps. IMG_1089 has 17 rallies (87 impacts, 32
bounces, 12 wall rebounds) and IMG_1086 has 2 (15 impacts, 7 bounces), both labelled
for events and court but not players. The scripts are the same as above; ±2 frames is
0.067 s at 30 fps, against 0.08 s at 25.

### The courts

From the back glass the near service line runs off both sides of the picture, so the
courts were marked from other landmarks: 6 on IMG_1086, where the furthest click is
5.7 px from the fitted court, and 7 on IMG_1089, within 1.7 px. All 39 labelled
bounces land inside the court.

The phone moved during IMG_1089: by the last rally the picture had shifted 6 px
sideways and 3 px up and turned 0.3°, mostly during one long rally. So the court was
marked on the first rally and moved onto each later one with the camera's movement,
fitted to fixed things in the picture (net posts, the glass frame, the wall's foot)
to within 2 px, or 3 px on the rally during which the phone moved. Unmoved, the
court would have been 6 to 8 px off on the last rally.

Depth is squeezed at the far end: half a metre down the court takes 109 px at the
near service line, 8 px at the net and 2 to 3 px in the far half, where the
player's own shots land (#95).

### The ball

| | IMG_1089, TrackNet | IMG_1089, WASB | IMG_1086, TrackNet | IMG_1086, WASB |
| --- | --- | --- | --- | --- |
| Ball found during rallies | 65 % | 62 % | 65 % | 65 % |
| Bounces: ball within 15 px | 12 of 32 | 9 of 32 | 3 of 7 | 4 of 7 |
| Median distance where found, bounces | 7.9 px | 13.0 px | 2.9 px | 6.4 px |
| Events with a candidate within ±2 frames | **0.65** | **0.64** | 0.70 | 0.74 |

- **WASB's lead over TrackNet is gone here.** It finds the ball as often, and is
  further from the labelled bounces. Both run with weights trained on other footage.
- **A third of IMG_1089's events have no candidate,** so no event model can find
  more than 64 % of them. Where the ball is lost has not been measured yet.
- 15 px is two or three ball widths at 720p but less at 1080p, so these counts
  compare the trackers with each other, not with Tapia.

### Events

Boosted trees, close hits merged. "Hits between points" are reported before a serve
or after a point, where every one is false.

| IMG_1089 | Impacts P / R | Bounces P / R | Hits between points |
| --- | --- | --- | --- |
| Ships: trained on all ten Tapia rallies | 0.31 / 0.25 | 0.39 / 0.22 | 55 |
| Trained on the other half of IMG_1089's rallies | 0.54 / 0.16 | 0.75 / 0.19 | 17 |
| Trained on IMG_1089's other 16 rallies | 0.46 / 0.22 | 0.57 / 0.12 | 18 |
| *For comparison: ships, on Tapia (halves)* | *0.69 / 0.54* | *0.55 / 0.34* | *1* |

| IMG_1086 | Impacts P / R | Bounces P / R | Hits between points |
| --- | --- | --- | --- |
| Ships: trained on Tapia | 0.60 / 0.40 | none reported | 1 |
| Trained on all of IMG_1089 | 0.60 / 0.40 | 1.00 / 0.29 | 1 |

- **The broadcast model does not carry over.** On IMG_1089 it finds a quarter of the
  hits, and only 3 in 10 of the hits it reports are real. It also reports 55 hits
  between points, when players knock the ball around or pick it up. Broadcast
  cameras mostly cut away then, so the model has hardly seen it.
- **Trained on the phone, it is more careful, not better.** It reports far fewer
  false hits, but finds fewer real ones. Its training holds about 40 to 80 hits
  against hundreds of candidates that are not events, too few to learn from.
- **IMG_1086 is too small to choose between them:** both find the same 6 of 15 hits.
- **The hitter is right about one time in four** (below).
- **The model reads ball speed in pixels per frame,** and leans on it most. The
  phone's 1080p at 30 fps reads the same real speed 1.25 times faster than Tapia's
  720p at 25 (#94).

### Hitters (#93)

The scripts learn which tracked person is which player from labelled boxes. In a
clip of one session each person keeps one number for the whole clip, so the phone
clips' players are boxed once, at each rally start (`--rally-start-boxes`). The
hitter is the player nearest the ball, as in the pipeline:

| Hits found by the trees | Hitter right |
| --- | --- |
| IMG_1089, trained on Tapia | 7 of 22 |
| IMG_1089, trained on its other rallies (halves / one rally at a time) | 3 of 14 / 4 of 19 |
| IMG_1086, trained on Tapia / on IMG_1089 | 2 of 6 / 1 of 6 |
| *Tapia, for comparison* | *64 of 75* |

About one in four, what guessing among four players would get. From behind the back
glass, the player nearest the ball in the picture is often the wrong one, and the
far players are tracked only half the time (#96). On the same clips, the near player
whose wrist moves fastest around a near-team hit is the hitter 70 % of the times it
names one (the #60 trial; #97 makes it a pipeline step).

Numbering players from where they stand at each rally start was tried first and
dropped: the labels follow each person through the clip, and partners serve from
either side, so position can't say who is who.

### Next

- **#97:** name the near hitter from the swing.
- **#96:** find the far players.
- **#94:** one model trained on broadcast and phone rallies together (the units
  are done: see the section below).
- **#79:** the ball tracker caps everything above; fine-tuning it on padel is the
  biggest lever.

### Reproducing

The phone footage is not published, so only the author can rerun these.

```bash
T=evaluation/labels/BEST-OF-AGUSTIN-TAPIA-RED-BULL-OUT-THE-COURT.json
P=evaluation/labels/IMG_1089.json
python scripts/predict_shot_events.py --labels $P --video <path>/IMG_1089.MOV
python scripts/compare_ball_trackers.py --labels $P --video <path>/IMG_1089.MOV
python scripts/train_event_classifier.py --labels $T --size wasb --test-labels $P
python scripts/train_event_classifier.py --labels $P --size wasb
python scripts/train_event_classifier.py --labels $P --size wasb --split rallies
python scripts/train_event_classifier.py --labels $P --size wasb \
    --test-labels evaluation/labels/IMG_1086.json
```

## Ball inputs in picture heights per second (#94, 2026-12-02)

The event model's ball speeds were in pixels per frame, and its windows in frames
("the last 4 positions up to 10 frames before"). The same real speed read 1.25
times faster on the phone (1080p, 30 fps) than on Tapia (720p, 25 fps), and a
60 fps clip (#108) would halve every window. Now the speeds are in picture
heights per second and the windows in seconds, set to the old frame counts at
25 fps (10 frames = 0.4 s); "frames hidden near the candidate" became the share
hidden. A test films the same bounce at 25 fps in 720p and at 50 fps in 1080p
and gets the same inputs. The shipped model is retrained on the same ten Tapia
rallies.

Impact and bounce precision / recall at ±2 frames, boosted trees:

| Trained on → scored on | Impacts before | Impacts after | Bounces before | Bounces after | Hits between points |
| --- | --- | --- | --- | --- | --- |
| Tapia, halves | 0.69 / 0.54 | 0.69 / 0.54 | 0.55 / 0.34 | 0.55 / 0.34 | 1 → 1 |
| Tapia, one rally at a time | 0.71 / 0.54 | 0.71 / 0.54 | 0.67 / 0.42 | 0.67 / 0.42 | 1 → 1 |
| Tapia → Qatar (30 fps) | 0.60 / 0.50 | 0.62 / 0.67 | 0.33 / 0.40 | 0.40 / 0.40 | 0 → 0 |
| Tapia → IMG_1089 | 0.31 / 0.25 | 0.29 / 0.21 | 0.39 / 0.22 | 0.27 / 0.12 | 55 → 46 |
| IMG_1089, one rally at a time | 0.55 / 0.26 | 0.58 / 0.24 | 0.50 / 0.12 | 0.57 / 0.12 | 21 → 22 |
| Tapia → IMG_1086 | 0.60 / 0.40 | 0.83 / 0.33 | – | 1.00 / 0.14 | 1 → 1 |

- **Tapia is unchanged, as it must be:** within one video the new inputs are the
  old ones times a constant, and the trees only use their order.
- **Qatar, the other 25-vs-30 fps broadcast clip, gains:** 8 of its 12 hits found
  instead of 6, the hitter right on all 8. A small clip, so a hint, not proof.
- **The phone barely moves.** IMG_1089 impacts lose a few points (3 or 4 of 87
  impacts: noise), bounces lose more, and 9 fewer hits are reported between
  points. The units were not what held the phone back: the view is. A ball seen
  from behind and below moves up the picture as it flies away, where on
  broadcast it moves across; that needs phone rallies in training (#94 steps 2
  and 3) and more of them (#108).

```bash
python scripts/train_event_classifier.py --labels $T --size wasb \
    --save-model src/courtvision/analytics/ball_events_model.json
python scripts/train_event_classifier.py --labels $T --size wasb --test-labels $Q
```

## Our court only: the rest of the picture blacked out (2026-12-05, -06)

From the back glass the next courts are in the picture. `detectors/court_crop.py`
keeps our court's floor with 2 m around it, raised 8 m over the far glass, down
to the bottom of the picture at the near end (where the phone stands the court
projects to infinity), and the whole band across the top of the picture above
that, where lobs fly. The rest, the next courts beside ours, is black. WASB then
runs on that (`compare_ball_trackers.py --court-crop`, cached as `wasb-crop`).

The first version had no top band. Scored against the ball labelled on every
frame of IMG_1089 (#77, 2729 frames with the ball seen, 1354 with it hidden or
out of the picture), it cut 17 % of our own ball: lobs climb higher in the
picture than the raised far corners, most near the net, where the court is
bigger in the picture. Frame by frame (right: within 10 px of the label):

| IMG_1089 | Right | Wrong place | Missed | A ball where none is seen |
| --- | --- | --- | --- | --- |
| WASB | 66 % | 13 % | 20 % | 28 % |
| Our court only, without the top band | 56 % | 4 % | 40 % | 11 % |
| **Our court only** | **68 %** | **5 %** | 26 % | **12 %** |

The labels were made by accepting the version without the top band's
suggestions where they were right, which favours that version; it still scores
lowest.

| IMG_1089, event model (rallies held out) | WASB | Our court only |
| --- | --- | --- |
| Impacts P / R | 0.55 / 0.26 | **0.66 / 0.31** |
| Bounces P / R | 0.50 / 0.12 | 0.86 / 0.19 |
| Hits reported between points (boosted trees / logistic regression) | 21 / 126 | **16 / 77** |
| Events with a candidate within ±2 frames | 0.65 | 0.62 |

- **WASB puts a ball where there is none on 28 % of the frames where ours can't
  be seen, and in the wrong place on 13 % of those where it can**: mostly the
  next courts' balls and lights. Our court only, both drop to about a third,
  and it is right as often.
- **The event model gains on everything but recall's ceiling:** cleaner paths
  give it better speeds and turns.
  Measured with the inputs in pixels per frame; in picture heights per
  second (#94) it is 0.67 / 0.30 impacts with 18 hits between points, the
  same within noise.

Why the events still have no candidate (`scripts/why_no_candidate.py`, IMG_1089
and IMG_1086, 154 events):

| Reason | WASB | Our court only |
| --- | --- | --- |
| With a candidate | 102 | 99 |
| No ball within ±2 frames | 23 | 37 |
| A ball, but elsewhere (another court, or over 100 px from a clicked event) | 7 | 1 |
| The ball in pieces shorter than 3 positions, which the finder drops | 12 | 5 |
| A longer piece that neither ended nor turned 30° | 10 | 12 |

With the wrong balls gone, **the tracker missing the ball at the event is the
main loss (37 of 55)**: the case for fine-tuning it on phone clips (#79), now
that IMG_1089 has the ball on every frame. The finder's own rules lose 17.

## Fine-tuning WASB on padel (#79, 2026-12-06)

A first check on one clip: IMG_1089's ball, labelled on every rally frame
(#77), split by rally, never a rally in two parts: 10 rallies train, 2 pick
the epoch, 5 test. The model sees our court only, as it runs; hidden and out
frames are taught as "no ball". `scripts/finetune_wasb.py`, run on a free
Colab T4 (`notebooks/finetune_wasb.ipynb`): 8 epochs, about 6.5 minutes each
for all layers and 3 for the late ones (a batch of 8 at full resolution needs
over 10 GB, more than the M4's shared memory could spare).

| IMG_1089, 5 test rallies (709 frames with the ball seen, 348 without) | Right | Wrong place | Missed | Ball made up | F1 |
| --- | --- | --- | --- | --- | --- |
| Tennis weights | 65 % | 7 % | 27 % | 10 % | 0.74 |
| Padel, late layers only (last stage and output) | 76 % | 4 % | 20 % | 7 % | 0.83 |
| **Padel, all layers** | **80 %** | **5 %** | **15 %** | **5 %** | **0.85** |

Right (all layers), per test rally: 63 → 84 %, 64 → 73 %, 57 → 83 %, 84 → 89 %
and 51 → 67 %; the ball made up falls on four of the five.

- **Fine-tuning works, and all layers beat the late ones,** mostly on misses
  (27 % → 15 % against 20 %): a missed ball is one the early layers never
  respond to, which retraining the late layers can't change.
- **One clip only.** Same day, court and phone spot as the training rallies;
  another clip is the real test.
- The tennis weights score 72 % right on the same rallies on the M4 and 65 % on
  Colab, where the video is decoded by another build and the network runs on
  another GPU. Each comparison above is on the same machine and frames.

### On clips it never saw

The ball labelled on every rally frame of IMG_1086 (2 rallies, 481 frames) and
IMG_1099 (4 rallies, 910 frames, filmed from higher behind the near baseline,
a coach in front of the camera), neither used in training. The labels were
made from the tennis weights' suggestions, which favours them where they were
accepted (`scripts/score_ball_weights.py`, on the M4):

| Clip | Weights | Right | Wrong place | Missed | Ball made up | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| IMG_1086 | tennis | 76 % | 2 % | 22 % | 7 % | 0.85 |
| IMG_1086 | padel, all layers | 76 % | 3 % | 21 % | **1 %** | 0.85 |
| IMG_1099 | tennis | 65 % | 2 % | 33 % | 6 % | 0.78 |
| IMG_1099 | padel, all layers | **74 %** | 3 % | **23 %** | 4 % | **0.83** |

- **It carries over to another phone spot:** on IMG_1099, 9 points more of the
  ball found and a third fewer misses.
- **On IMG_1086 it finds the same balls but almost never makes one up.**
- Trained on one clip; the next step is training on all three, holding rallies
  of each out.

### Trained on five clips

The ball labelled on every rally frame of five clips: IMG_1089, 1086, 1099,
1084 and 1085. Every third rally of each clip is held out for testing, so the
test is 5 rallies of IMG_1089 (the same ones as above), one of IMG_1086 and
one of IMG_1099. IMG_1084 and 1085 have a single rally each and are only
trained on. 16 rallies train, 2 pick the epoch, 7 test. All layers, 8
epochs, on a free Kaggle T4 (`notebooks/finetune_wasb_kaggle.ipynb`), about
15 minutes an epoch. Scored again on the M4, all three weights on the same
7 test rallies (1413 frames: 997 with the ball seen, 416 without):

| Weights | Right | Wrong place | Missed | Ball made up | F1 |
| --- | --- | --- | --- | --- | --- |
| Tennis | 73 % | 5 % | 22 % | 11 % | 0.80 |
| Padel, IMG_1089 only | 80 % | 3 % | 18 % | **5 %** | 0.86 |
| **Padel, five clips** | **83 %** | 4 % | **13 %** | 7 % | **0.87** |

Per clip, right / ball made up:

| Clip (test rallies) | Tennis | IMG_1089 only | Five clips |
| --- | --- | --- | --- |
| IMG_1089 (5) | 72 % / 11 % | 81 % / 5 % | **84 %** / 7 % |
| IMG_1086 (1) | 82 % / 21 % | 80 % / **0 %** | **84 %** / 5 % |
| IMG_1099 (1) | 70 % / 4 % | 71 % / **2 %** | **75 %** / 8 % |

- **More clips find more of the ball:** misses fall from 18 % to 13 %, on
  every clip, most on IMG_1099, the other phone spot (27 % → 22 %).
- **But they make up a little more:** 5 % → 7 % of the frames without a ball.
  The weights trained on IMG_1089 alone were the most careful.
- **F1 barely moves (0.86 → 0.87)**: the gain is real but small. IMG_1086 and
  IMG_1099 have one test rally each, so their rows are a rough guide only.
- The check F1 was flat at 0.88 over the last two epochs: more epochs would add
  little; more clips, from other courts and phone spots, should add more.
- The labels of IMG_1084 and 1085 were made from the IMG_1089 weights'
  suggestions; both are training clips only, so no test score leans on them.
