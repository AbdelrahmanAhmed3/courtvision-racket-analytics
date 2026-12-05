# Evaluation

CourtVision's accuracy is measured against hand labels. Terms (Source video, Segment,
Clip, Rally, Impact, Bounce, Wall rebound, Player) are defined in [CONTEXT.md](../CONTEXT.md).

## Source videos

Footage is never committed (ADR 0002). Labels are committed in `evaluation/labels/`,
one JSON file per source video, named after it. A whole compilation is labelled, so
no timestamps are needed: segments record their own frame ranges.

| Video file | Source | Notes |
| --- | --- | --- |
| `BEST-OF-AGUSTIN-TAPIA-RED-BULL-OUT-THE-COURT.mp4` | [Premier Padel on YouTube](https://www.youtube.com/watch?v=ZSneXJfDqjI), 720p | 7.5 min compilation: many courts, lighting and shirt colours, points played outside the court |
| `youtube_gFl3ADnFRtc_15s.mp4` | [Daily Padel on YouTube](https://www.youtube.com/watch?v=gFl3ADnFRtc), 720p, 30 fps | 15 s, one rally at the Qatar Major (12 impacts), the README's demo clip. A test from another event: the event model never trains on it. Where the 15 s start in the video is not recorded yet |
| `IMG_1086.MOV` | Our own recording, not published | 46 s, 1080p, 30 fps, from a phone on the near back glass; 2 rallies (15 impacts); players boxed at each rally start only |
| `IMG_1089.MOV` | Our own recording, not published | 7.7 min, same court, phone on the back glass again; 17 rallies (87 impacts); players boxed at each rally start only. The phone moved a few pixels during the clip, so each rally has its own court |
| `IMG_1099.MOV` | Our own recording, not published | 1.3 min, 1080p, 30 fps, from higher behind the near baseline, a coach standing in front of the camera; 4 rallies (23 impacts, all with strokes, far players' too); players boxed at each rally start only. The coach feeds the first ball of every rally (`coach_feeds`), so no rally starts with a serve; bounces he hides are labelled out of sight |
| `IMG_1102.MOV` | Our own recording, not published | 2.2 min, filmed upright (1080 × 1920), 30 fps; a coach feeds every rally (`coach_feeds`); 6 rallies (51 impacts, all with strokes, far players' too); players boxed at each rally start only |

Download a video into `data/raw/` (ignored by git), for example:

```bash
pip install -e ".[media]"
yt-dlp -f "bv*[height=720][ext=mp4]" -o "data/raw/BEST-OF-AGUSTIN-TAPIA-RED-BULL-OUT-THE-COURT.%(ext)s" \
    "https://www.youtube.com/watch?v=ZSneXJfDqjI"
```

## Labelling a source video

```bash
pip install -e ".[local]"   # RF-DETR proposes player boxes
python scripts/label_clip.py --input data/raw/<video>.mp4 --source-url "<link>"
```

For a clip of one session, such as a phone on the back glass, add
`--rally-start-boxes` on the first run: players are boxed only at each rally start,
enough to tell who is who, since each person keeps one number for the whole clip
(see [Player numbers](#player-numbers)).

The first run finds camera cuts and splits the video into **segments**. Labels save
after every change; run the same command again to continue, with `--frame <n>` to
open at a frame, and with `--max-height` to fit a video filmed upright on a
smaller screen (900 px by default). The side panel shows a
checklist for the current segment and frame, and every key.

Label each rally in **two passes**, then the strokes:

- **Events pass, frame by frame.** Play with `space`, pause near each shot, then step
  with `a` / `d` to the exact frame of each impact, bounce and wall rebound. Never
  place events while jumping between box frames with `g`: box frames are a second
  apart, and an impact even a few frames off cannot be scored.
- **Boxes pass.** `g` to the next box frame, `p` to copy the players, check, `y`.
- **Strokes pass**, once the impacts are done: `t` from hit to hit (see
  [Strokes](#strokes)).

For each segment:

1. **Label or skip** it (`l` / `o`). Label segments that show one rally from the
   main camera. Skip replays, close-ups and crowd views. If a cut was missed, press
   `c` on the first frame after it; if a segment was split where there is no cut,
   press `m` to merge it with the previous one. A segment holds one rally: if it
   shows two points, press `c` between them.
2. **Rally start** (`r`): the frame of the serve's impact. **Rally end** (`e`): the
   frame the ball is dead (second bounce, net, out, or play visibly stops). The
   server's bounce before serving is not labelled: it comes before the rally starts.
   On the serve's frame press `r`, then the server's number. If the segment starts
   after the serve, press `r` on its first frame. After a fault, the rally starts at
   the second serve; do not label the first. To move a start or end that is already
   set, press `r` or `e` twice: one press never moves it, so a slip cannot.
3. **Impacts** (`1`-`4`): on the frame where the racket meets the ball, press the
   hitter's number. Use the closest frame if the contact falls between two. To
   change the hitter of an impact already there, press the new number twice: one
   press never changes it, so a number meant for a box cannot.
4. **Bounces** (`b`, then click the ball): the frame the ball touches the floor,
   including the serve's bounce in the service box. If a bounce is out of sight,
   behind someone or below the picture, step to about where it happens and press
   `b` twice: a bounce out of sight has no position, so the rules checks count it
   but nothing is scored against it.
   **Wall rebounds** (`w`, then click): the frame it touches glass or mesh, whether
   play goes on or the point ends there. Label what happens, not whether it was
   legal. The net, a player's body and a ball leaving over the walls are not wall
   rebounds. Click where the ball is in the image. Positions are image pixels; court
   positions come later, once a segment can be calibrated.
5. **Player boxes** on every 25th frame of the rally (one per second at 25 fps; `g`
   jumps to the next one that is not done): RF-DETR proposes boxes. Click a player's
   box and press their number. If a box is loose or cut off, keep it selected and
   drag a tighter one to resize it; drag with nothing selected to draw a missing box.
   On later box frames, `p` copies the players from the previous finished box frame
   onto the new proposals (and copies a box as-is if the detector missed a player);
   check them, fix any mistake, then press `y`.
   Press `y` when every player you can see is assigned: boxes left without a player
   (crowd, officials, ball kids) are removed. Box a player even when they are outside
   the court. Do not box a player you cannot see.

   The boxes start as RF-DETR proposals, so accepting them unchanged favours RF-DETR
   when comparing detectors (#6). Tighten any box that does not fit the player.
6. **Court** (`k`), on any frame of the segment. The tool asks for padel landmarks
   one at a time: click each, or press `x` if it is not in the picture, then `k` to
   save once four or more are clicked. `u` goes back one landmark and removes its
   click, to fix a misclick. The first four it asks for are the default:
   where each service line meets the side wall, far left, far right, near right,
   near left. They are painted and sharp, while boards and glass often hide the near
   floor corners. Then come the service-line Ts, where the net meets each side wall
   and the middle, on the floor, and the four corners. Four points must not have
   three on one line: the far service line's ends and T plus one more cannot place
   the court.

   The tool then draws the court from the points. Check the drawing: the far
   baseline on the bottom of the far glass, the net line where the net meets the
   floor, the centre and service lines on the painted ones. If they are off, press
   `k` and click again; `esc` keeps the old points. Four points fit exactly, so only
   the drawing shows a bad click. With five or more the court is fit to all of them,
   and each click shows how many pixels it is from the fitted court: a click much
   further than the others is the bad one. The drawn near baseline is the least
   reliable part: a camera lens bends straight lines, which no fit of a flat court
   can model.

   **Phone on the back glass.** The near service line runs off both sides of the
   picture: skip its ends and click the far service line's ends and T, the near T,
   and where the net meets each side wall (the far corners too, if they are clear).
   The near half then rests on one point, the near T, so check its drawn lines most
   closely. The camera stays put for the whole clip, so on each later segment press
   `k` then `p` to copy the court from the nearest earlier segment that has one.

### Strokes

Each hit by the near team (players 1 and 2) gets the stroke that made it. The far
players are left out by default: from the back glass they are about 80 px tall,
too small to tell a víbora from a bandeja. On a clip where they are clear enough,
run with `--far-strokes` and `t` asks for every player's hits. The detailed stroke
is labelled once, and each belongs to a group, so a first model can learn the
groups from the same labels and later ones split them. Label the swing you see,
not what it was meant to do: a chiquita is a forehand, a backhand or a volley, and
how soft and low the ball went comes from the ball track.

Press `t`: the tool goes to half a second before the next hit without a
stroke. Play it (`space`, or step with `a` / `d`), watch the swing through the hit,
and press the stroke's key; the tool moves on to the next hit. While a stroke is
asked for, the side panel lists the keys, and `s` and `f` set strokes instead of
jumping 10 frames. `t` skips a hit; `t` on a hit's own frame changes its stroke;
`x` clears it; `u` undoes it and goes back to the hit; `esc` stops.

In a clip where a coach under the camera feeds the first ball of every rally, press
`h` once: the whole video is then marked as coach-fed, no rally is expected to start
with a serve, and `s` is refused while a stroke is asked for.

| Key | Stroke | Group | What it is |
| --- | --- | --- | --- |
| `s` | serve | serve | the serve, first or second |
| `f` | forehand | ground stroke | after the bounce, on the racket side, off the glass too |
| `b` | backhand | ground stroke | after the bounce, on the other side, off the glass too |
| `v` | forehand volley | volley | before the bounce, below the shoulder, racket side |
| `c` | backhand volley | volley | before the bounce, below the shoulder, other side |
| `j` | bandeja | overhead | above the head, controlled and sliced, to keep the net |
| `i` | víbora | overhead | above the head with a faster, whipping side-slice swing |
| `m` | smash | overhead | a hard overhead to win the point, flat or out over the walls |
| `r` | rulo | overhead | a smash with topspin, the racket brushing over the ball |
| `p` | bajada | overhead | attacking a high ball as it comes down off the back glass |
| `l` | lob | lob | a high ball over the players at the net |
| `o` | drop shot | soft | a soft ball that dies just over the net |
| `g` | glass | other | hit backwards into your own glass so it goes back over the net |
| `z` | unsure | other | the stroke can't be told, or the hit is hidden |

### Checking labels

The rules of padel catch many labelling mistakes. Press `n` to jump to the next
frame that breaks one; the side panel says what is wrong there. To list them all:

```bash
python scripts/check_labels.py evaluation/labels/*.json
```

- **A team hits twice in a row.** Never legal, so an impact was missed or a player
  number is wrong.
- **Two bounces between impacts.** The second bounce ends the point, so if play goes
  on, one of them is not a bounce.
- **A serve returned before it bounced**, which is never legal.
- **An event outside the rally**, or a rally that starts mid-segment but not on the
  serve's impact. In a video the coach feeds (`h`), the rally isn't expected to
  start on a serve, and a hit labelled serve is the problem instead.
- **A hit and a bounce or wall rebound on the same frame.** The ball can't touch
  the racket and the floor or glass at once.
- **A stroke that doesn't fit the bounces before it:** a volley after a bounce, a
  forehand or backhand with no bounce (or a missed bounce out of sight), a serve that
  isn't the rally's first hit, or a far player's glass or bajada with no wall
  rebound. The near back glass is behind the camera, so near players' rebounds
  can't be labelled and aren't checked.
- **A hit by the team whose side the ball didn't bounce on.** A bounce within 5% of
  the court's length from the net (about 1 m) counts for neither side, since a click
  a few pixels off would move it across.
- A rally with no start or end, box frames not done, a segment not reviewed.

The checks point at frames worth a second look; they cannot prove labels right.

### Player numbers

Numbers are per segment. At the rally start, the team **nearer the camera** is 1
and 2, the far team is 3 and 4; within each team, the player on the **left of the
image** gets the lower number. Then follow the **same person** for the whole
segment, even if partners swap sides.

**A clip of one session** (one match, one fixed camera) numbers each person once,
at the first labelled rally start by the rule above, and keeps that number for the
whole clip: a player serving from the other side the next point keeps theirs. A
per-player stat then means one person. Box the players at each rally start, so the
scripts can tell who is who.

## Labelling the ball on every frame

Training and scoring the ball tracker (#77, #79) needs the ball on every frame
of the rallies, not only at bounces. `scripts/label_ball.py` is a tool of its
own: it reads the clip's labels (rallies and court) but never changes them, and
saves to `evaluation/labels/<clip>--ball.json`.

First mark the rallies and the court with `label_clip.py`, and cache the
tracker's ball on our court only, which the tool suggests:

```bash
python scripts/compare_ball_trackers.py --labels evaluation/labels/<clip>.json \
    --video <clip> --court-crop
python scripts/label_ball.py --input <clip>
```

On each frame of each rally, the tracker's ball is a yellow ring, and the side
panel shows the patch around it three times bigger.

| Key | |
| --- | --- |
| `space` | the suggestion is right: keep it and go to the next frame |
| click | the ball is here; click the zoom for the exact spot |
| `h` | hidden: in the picture, but behind a player, the racket or a post |
| `o` | out of the picture: above its top edge, or beyond a side |
| `a` / `d`, `s` / `f` | one / ten frames back and forward |
| `n` | the next frame without a label |
| `,` / `.` | previous / next rally |
| `x` | delete this frame's label |

Click the centre of the ball. When it is blurred into a streak, click the
streak's middle. A ball in the picture that can't be told from a light or a
line is hidden, not guessed. Earlier labels show as small green dots, so a
wrong click stands out from the ball's path.

The tool opens where labelling stopped. Every action saves. A 30 s rally at 30
fps is 900 frames; at about half a second a frame where the suggestion is right,
expect about 8 minutes, more where the tracker loses the ball.
`check_labels.py` checks the ball files too and says how much is labelled.

## Scoring predictions

```bash
python scripts/score_events.py --labels evaluation/labels/<video>.json \
    --predictions predictions.json
```

Predictions are JSON, `{"events": [{"kind": "impact", "frame": 512}, ...]}`, with
kinds `impact`, `bounce` or `wall_rebound`. To produce them from today's shot code
(`analytics/shots.py`) on every labelled rally, run
`scripts/predict_shot_events.py` with the same `--labels` and `--video`
(`--method tracklets` for the newer impact detection); results are in
`reports/ball_events.md`. The scoring script prints, per kind:

- **Precision**: the share of predictions that match a labelled event.
- **Recall**: the share of labelled events that a prediction matches.
- **Mean error**: predicted minus labelled frame over the matches; above zero means
  late.

A prediction matches a labelled event of the same kind at most `--tolerance` frames
away (default 2, 0.08 s at 25 fps). Each labelled event takes **at most one**
prediction, so three predictions for one impact are one hit and two false alarms.
Pairs are chosen all at once (the Hungarian algorithm), because taking the nearest
prediction for each label in turn can use up the only one a later label could have
matched. Only labelled rallies count, widened by the tolerance; predictions anywhere
else are ignored.

The pairing gives predictions the benefit of the doubt: a false alarm next to a
missed event counts as a hit, because frames alone cannot say which event a
prediction was meant for. This can only happen when two labelled events of one kind
are at most twice the tolerance apart. In the Tapia labels at ±2 frames, that is 3
pairs of wall rebounds (the ball touching two walls in a corner) and never two
impacts or two bounces, which are at least 8 and 14 frames apart.

## Scoring player detection

```bash
python scripts/score_detectors.py --labels evaluation/labels/<video>.json \
    --video data/raw/<video>.mp4 --detector rfdetr --size nano
python scripts/score_detectors.py --labels evaluation/labels/<video>.json \
    --video data/raw/<video>.mp4 --detector roboflow --model-id <project>/<version>
```

The detector runs on every finished box frame, and its detections are cached in
`outputs/detections/`. A detection is a hit when it overlaps a labelled box by
`--min-iou` (default 0.5), one labelled box per detection. Two rows are printed:

- **As the pipeline keeps them**: people whose feet are on the segment's court plus
  0.5 m, the four most confident. Crowd and officials are never false alarms, so
  detectors that find everyone are not punished for it.
- **All people found**: every detection, to show what the filter removes.

Every labelled player counts towards recall, including players outside the court.

## File format

Schema version 6, produced by `courtvision.evaluation.labels` (field order in saved
files may differ; coordinates are floats). Version 1 files, without court points,
version 2 files, whose court points are always the four service-line ends, and
version 3 files, without strokes, version 4 files, without bounces out of sight,
and version 5 files, without `coach_feeds` (they load as served rallies), still
load and are saved as version 6.

```jsonc
{
  "schema_version": 6,
  "video": "BEST-OF-AGUSTIN-TAPIA-RED-BULL-OUT-THE-COURT.mp4",
  "source_url": "https://www.youtube.com/watch?v=ZSneXJfDqjI",
  "fps": 25.0, "width": 1280, "height": 720, "frame_count": 11244,
  "box_interval": 25,                       // box frames are multiples of this;
                                            // null: only at each rally start
  "coach_feeds": false,                     // true: a coach feeds every rally, no serves
  "segments": [
    {
      "start": 462, "end": 915,             // frames; end is exclusive
      "status": "label",                    // "label", "skip" or "unreviewed"
      "rally_start": 500, "rally_end": 880,
      "events": [
        // stroke: a near-team impact's stroke (see Strokes), or null
        {"kind": "impact", "frame": 512, "player": 1, "x": null, "y": null,
         "stroke": "bandeja"},
        {"kind": "bounce", "frame": 530, "player": null, "x": 640.0, "y": 410.0,
         "stroke": null},
        {"kind": "wall_rebound", "frame": 545, "player": null, "x": 980.0, "y": 300.0,
         "stroke": null},
        // a bounce out of sight: a frame, no position
        {"kind": "hidden_bounce", "frame": 560, "player": null, "x": null, "y": null,
         "stroke": null}
      ],
      "boxes": {"525": [{"x1": 430.0, "y1": 245.0, "x2": 485.0, "y2": 358.0, "player": 1}]},
      "reviewed_box_frames": [525],         // box frames whose boxes are final
      // where the service lines meet the side walls: far left, far right,
      // near right, near left
      "court_points": [[378.0, 230.0], [897.0, 230.0], [1140.0, 500.0], [135.0, 500.0]]
    },
    {
      // any other four or more landmarks are named, from a phone on the back glass
      // for example (names from courtvision.calibration.landmarks)
      "court_points": {
        "far_left_service_intersection": [612.0, 401.0],
        "far_right_service_intersection": [1301.0, 398.0],
        "far_service_center": [957.0, 399.0],
        "near_service_center": [962.0, 612.0],
        "left_net_point": [420.0, 455.0],
        "right_net_point": [1490.0, 451.0]
      }
    }
  ]
}
```

Coordinates are pixels in the original video. Only reviewed box frames count as
labels; other frames in `boxes` hold unreviewed model proposals.

### Ball labels

`<clip>--ball.json` (`courtvision.evaluation.ball_labels`, schema 1) holds one
list per labelled rally, keyed by the segment's start frame, with one entry
per labelled frame: `[frame, x, y]` for a seen ball (image pixels), or
`[frame, "hidden"]` / `[frame, "out"]`.
