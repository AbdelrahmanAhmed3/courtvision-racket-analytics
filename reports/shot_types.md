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

## Next

- More labelled strokes, about 300 near hits, to learn ground strokes, lobs and
  the rare strokes.
- The event model trained on the phone clips (#94).
- Volley or ground stroke from whether the ball bounced on the hitter's side
  before the hit, and the contact point from the ball's path through the frames
  where it is hidden.
- Shot types in `shots.csv`, the report and the PDF (#62).
