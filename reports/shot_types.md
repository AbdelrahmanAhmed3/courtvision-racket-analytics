# Shot types from the near players' pose (#62)

## First classifier (2026-12-01)

Each near-team hit (P1 and P2) is described by the hitter's pose from half a
second before to a quarter of a second after it (`analytics/shot_types.py`): the
racket wrist's height and side of the body at contact, the elbow angle, the
swing's speed and path, and where the player stands. Models are cross-validated
by rally (5 folds, a rally's hits never in both training and test), on the
labelled phone clips IMG_1083–1086, 1089, 1099 and 1102: **81 hits from 30
rallies** with a stroke (hits labelled "unsure" are left out; 9 more had no
pose). Produced by `scripts/train_shot_classifier.py --labels <files>`, which
prints every table below.

The hitter's pose comes from the track named after the labelled player at 56
hits. At the other 25 the tracker had lost who was who, and the near player on
the labelled player's side of the picture (P1 left, P2 right) is taken, which is
wrong where the partners have crossed.

### Groups

| Model | Right (rallies held out) |
| --- | --- |
| Always "volley" | 35 % |
| Wrist above head = overhead, else volley | 47 % |
| Boosted trees | 57 % |
| Random forest | 59 % |
| **Logistic regression** | **63 %** |

| Group | Labelled | Predicted | Right | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Volley | 28 | 32 | 24 | 75 % | 86 % |
| Overhead | 19 | 20 | 16 | 80 % | 84 % |
| Ground stroke | 14 | 11 | 4 | 36 % | 29 % |
| Serve | 10 | 14 | 7 | 50 % | 70 % |
| Lob | 8 | 3 | 0 | 0 % | 0 % |
| Other | 2 | 1 | 0 | 0 % | 0 % |

### Strokes

| Model | Right (rallies held out) |
| --- | --- |
| Always "backhand volley" | 20 % |
| **Boosted trees** | **43 %** (group right: 59 %) |
| Random forest | 41 % |
| Logistic regression | 42 % |
| Boosted trees, with the side rule below | 47 % |

The best model is picked by the same held-out score it reports, so its score is
a little optimistic.

Backhand volley (precision 63 %, recall 75 %), forehand volley (58 %, 58 %) and
serve (50 %, 60 %) are learned; lobs and the strokes with 2 or 3 examples
(backhand, glass, smash, rulo, bajada) are never right.

### What the numbers say

- **Volleys and overheads are learned; ground strokes and lobs are not.** A lob
  is told apart by what the ball does afterwards, a high arc, which the pose
  can't see; ground strokes need more examples.
- **81 hits is little:** one hit is 1.2 points, so differences of a few points
  between models are noise. More labelled strokes matter more than a better
  model.

## The racket wrist, not the fastest one

The hitting wrist was first the one that moved fastest around the hit. That was
the free (left) wrist at 43 of 81 hits, and at 13 of 16 backhand volleys, so the
model learnt "free arm moving fast = backhand volley" and called víboras, where
the free arm swings hard to turn the body, backhand volleys (seen in the
IMG_1100 demo). Every labelled player is right-handed, so the racket wrist is
now the right one. The scores barely moved (strokes 49 → 43 %, groups 60 → 63
%, within the noise above), but the features now describe the arm with the
racket.

## Which side of the body: a rule before the model

From behind, a right-hander's forehand-side shots are hit right of the body and
backhand-side ones left of it. Where the racket wrist is seen at contact, that
rule gives the side right for **45 of 47** forehand- or backhand-side hits. So
the model's most likely stroke on the rule's side is taken (`pick_stroke`):

| Model | Right | Side swaps | With the rule: right | Side swaps |
| --- | --- | --- | --- | --- |
| Boosted trees | 43 % | 9 of 55 | **47 %** | **5 of 54** |
| Random forest | 41 % | 10 of 53 | 47 % | 5 of 53 |
| Logistic regression | 42 % | 9 of 52 | 46 % | 7 of 52 |

Where the racket wrist is hidden (21 of 81 hits: behind the body, or cut by the
picture's edge), the ball's side of the body at contact decides instead: right
for 21 of 25 hits on IMG_1086 and IMG_1089, the clips with a ball track (a
one-off check, not in a script; the training script has no ball track). The
ball is often lost exactly at contact, behind the hitter, so the nearest ball
seen can still be on its way in, on the wrong side.

## Demo on a new clip (IMG_1100, no strokes labelled)

IMG_1100 (2:40, landscape, filmed from the same spot as IMG_1099, so its court
outline is reused) has no labelled strokes; the author marked its hits by hand
(26 near hits) and checked the strokes by eye. `scripts/demo_shots.py --ball
<track> --draw-ball` draws the skeletons, a stroke per hit ("side from the ball"
or "racket and ball hidden" where the racket wrist is hidden) and the ball.

### Finding the hits automatically

This is an experiment for finding hits on the phone clips (#94), kept here
because the demo needed it. `scripts/demo_auto_shots.py` runs without labels: a hit is where the ball-event
model's impact and a near player's wrist-speed peak (at least 1.5 body heights a
second) come within 3 frames. `scripts/try_agreed_hits.py` scores it on IMG_1086
and IMG_1089 (53 near hits):

| Hits from | Found | Real | Near hits found |
| --- | --- | --- | --- |
| The ball model alone | 81 | 15 (19 %) | 28 % |
| Ball and swing agree | 25 | 12 (48 %) | 23 % |
| ... and the ball model's nearest player is the one who swung | 17 | 12 (71 %) | 23 % |

On IMG_1100 the author checked the 17 hits from "ball and swing agree": 9 were
real hits, and the stroke was right on 7 of those 9. Against the 26 hand-marked
near hits it found 6, and the stricter rule 4.

**Finding hits is the weak part, not naming them.** At about half the near hits
no ball is found within 2 frames of contact: from behind, the near player's
body and racket hide it. The ball tracker (WASB, trained on broadcast tennis)
and the event model (trained on a broadcast padel video) were also never trained
on this view. The sound of the hit was considered and dropped: the next courts'
hits sound the same.

## Two steps, with the ball (#117, 2026-12-12)

The stroke is now named in two steps. A small model picks the group (serve,
ground stroke, volley, overhead, lob) from the pose and eight inputs from the
ball's path. A player's rules then name the stroke inside the group:

- a ball that climbs after the hit is a lob;
- a bounce just before the hit rules out a volley and a serve;
- a serve is the first hit of a point: the ball was not past the net before it;
- an overhead needs the racket wrist up at contact, and is named by where the
  wrist is around the head, as on a clock: rulo 11, smash 12, bandeja 1 to 2,
  vibora 2 to 3, mirrored for a left-hander;
- forehand or backhand by the side of the body the racket wrist is on.

One blurred frame no longer decides: a hidden wrist is read from a nearby
frame, and the group is averaged over five frames around the hit.

Scores are right / close / bad. Close is the same group (vibora for bandeja);
bad is another group, or forehand for backhand. Random forest, at the labelled
hit moments unless said:

| Test | Before (pose, stroke directly) | Two steps, pose + ball |
| --- | --- | --- |
| IMG_1100, 20 hits, trained on the other phone clips | 9 / 6 / 5 | 16 / 1 / 3 |
| Phone clips and IMG_1100, 79 hits, rallies held out | not run | 53 / 6 / 20 |
| Another court, clip 1, 33 hits | 17 / 2 / 14 | 19 / 4 / 10 |
| Another court, clip 2, 25 hits | 13 / 3 / 9 | 12 / 5 / 8 |
| Clip 2 in the demo, at the hits it found itself, 25 hits | 14 / 1 / 10 | 15 / 4 / 6 |

The other court is a public video that is not in the repo: its hits were
checked by eye, and each clip was scored by models that never saw it.

**How far to trust these.** The rules' thresholds were chosen with the phone
clips and clip 1 in view, so those rows flatter the new model. Clip 2 was
checked afterwards and nothing was tuned on it: there the gain is fewer bad
misses in the demo (6 against 10), with about the same number exactly right.
Retraining with another seed moves any row by 2 to 3 hits.

What did not work:

- **The bounce rule off the phone clips.** It moved the phone clips from
  33 / 5 / 21 to 37 / 5 / 17, where the event model was trained, and changed
  nothing on IMG_1100 or the other court: the event model finds about half the
  real bounces.
- **Serves on an edited video.** A cut just before a serve hides the gap in the
  ball's path that the rule reads, so serves are not judged on the other court.
- **High volley against vibora.** Both are hit with the wrist at about 3
  o'clock, at shoulder height. A rule on the arm's direction gained two hits on
  clip 2 and lost one on clip 1, inside the noise, and was dropped.
- **Bajada.** Nothing yet says the ball came off the glass.

The demo's caption rule stays: overheads are still shown as "overhead" only,
since most of the remaining close misses are one overhead named for another.

## Next

- More labelled strokes, about 300 near hits, to learn ground strokes, lobs and
  the rare strokes.
- The event model trained on the phone clips (#94).
- More labelled high volleys and viboras, and a signal for the glass (bajada).
- The contact point from the ball's path through the frames where it is hidden.
- Shot types in `shots.csv`, the report and the PDF (#62).
