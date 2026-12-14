# vision-leaders

Gate perception from low-resolution cameras. Each agent of the
[`emergent_leaders`](../emergent_leaders/) swarm gets a forward camera, and a
small CNN maps its image to whether a gate is in view and the bearing to steer
along. The motion model, the leader bookkeeping and the gates are
`emergent_leaders`'; only the gate perception is replaced.

In `emergent_leaders` an agent becomes a gate leader when it senses a gate
post within 4 m in front of it, and aims at the gate centre (both posts
sensed) or at the lone post. Here the network decides both from the image.
A second network (`full.py`, see "Full behaviour from the camera") replaces
the whole rule instead: it maps each agent's image to its speed and turn rate.

## Camera (`camera.py`)

- 72 × 16 px, 8-bit RGB, 180° horizontal field of view; columns are equal
  steps in bearing (2.5° each), rows use the same angular step, heights
  project by perspective. The camera sits 0.2 m above the ground.
- Gate posts are orange cylinders, 1 m tall, of the motion model's post
  radius (0.15 m). Agents are grey cylinders, 0.25 m tall with radius 0.1 m
  (they are points in the motion model). Sky above the horizon, ground below.
- Pixels are area-sampled: an object fills the fraction of a pixel it covers,
  so a far post fades out instead of flickering. A post 4 m away is about
  2 px wide and 6 px tall.
- Objects are composited front to back, so nearer agents hide what is behind
  them. The posts stand above the agents, so their tops stay visible over the
  swarm. Rendering all 25 cameras takes about 6 ms per step.

![camera views](docs/camera_views.png)

## Teacher (`simulation.py`)

`VisionSimulation` renders every camera each step and computes the teacher's
gate perception alongside the network's:

- `teacher="full"` (default): the `emergent_leaders` rule with its perfect
  sensing within 4 m, whether or not the camera shows the posts. The network
  is trained on these labels.
- `teacher="camera"`: the same rule, but a post counts only if the camera
  shows at least half a pixel of it. This teacher fails at the gates: on the
  default slalom only 1 of 10 runs gets most of the swarm through all three
  gates (68% / 27% / 11% through), against 10 of 10 for the full rule. An
  agent passing between the posts sees only the post in front of it and turns
  into it. The full rule also senses the post behind, sees that the gate
  centre is behind, and stops aiming. With a 180° field of view this happens
  right at the gate; with 120° (the first design) it happens about 1 m before
  it, and the results were no better (1 of 10). Agents hiding the posts made
  no difference: the results were identical with invisible agents.

With the full teacher, the network has to learn from the image what the rule
senses directly, e.g. that a lone post close beside it means it is passing
through the gate.

With `ModelParams(lone_post_aim="centre")` the full teacher aims at the gate
centre also when it senses only one post (`train.py --lone-post-aim
centre`). Aiming at a lone post is what makes most agents miss a gate (see
the `emergent_leaders` README); the centre is privileged information for the
rule, but the camera often shows the far post beyond the rule's 4 m.

## Network (`network.py`)

`GoalNet`: three 3 × 3 convolutions (16, 32, 32 channels, the last two with
stride 2), a 64-unit hidden layer, and three outputs: the logit of "gate
target" and the bearing as (sin, cos), relative to the heading, positive to
the left. A fourth input channel holds each column's bearing. An agent leads
when the probability reaches 0.5 and then aims along the predicted bearing.

With `goal_weighting="confidence"` (`--goal-weighting confidence`), the
probability q itself weights the goal term instead: every agent pulls along
its predicted bearing with γ = q, in f = αp + βh + Gγg. Agents with q ≥ 0.5
still count as leaders (spacing, statistics, video).

Optional, for the `emergent_leaders` gate options (see Results): `near=True`
adds the logit of "within `gate_loose_radius` of the target gate's centre",
where agents stop aligning; `memory=True` feeds the previous output to the
bearing (not recommended: the network learns to copy it).

## Training (`train.py`)

1. **Behaviour cloning:** the full rule drives the swarm on 40 random courses
   (three-gate slaloms with 0–1.5 m offsets and four-gate winding courses with
   turns up to 45°, at the largest spacing the course rules allow), 300 s
   each. Every 20 steps (1 s) each agent's image is stored with the rule's
   label; images without a gate target are subsampled to 30%.
2. **DAgger:** three rounds of 20 runs in which the network drives; the rule
   labels the images it sees, they are added to the data, and the network is
   retrained on all of it.

Training on 22 CPU cores took 42 min (`goalnet.pt`; 44 min for
`goalnet_centre.pt`).

## Results

`models/goalnet.pt` was trained as above. Offline, on a held-out 10% of all
images (most of them from DAgger rounds), it agrees with the rule on whether
to lead for 98.8% of images; on images where the rule leads, the bearing
error has a median of 1.8° and a 90th percentile of 5.3°. After behaviour
cloning alone, these were 98.3%, 2.5° and 9.7°.

Closed loop (`python -m vision_leaders.evaluate models/goalnet.pt`; explorers
off, `sigma_leader` 0.7, swarm facing the course):

| suite | perception | through each gate | runs with > 50% through all |
|---|---|---|---|
| default slalom, seeds 0–9, 320 s | rule | 92 / 90 / 81% | 10 / 10 |
| | network | 90 / 91 / 71% | 10 / 10 |
| winding, 7 m, seeds 0–19, 600 s | rule | 93 / 57 / 40 / 31 / 25% | 5 / 20 |
| | network | 91 / 61 / 40 / 28 / 24% | 4 / 20 |

The network drives about as well as the rule it imitates. On the winding
courses both lose the swarm at sharp turns (see the `emergent_leaders`
README), so the network isn't the limit there. The closed-loop effect of
DAgger was not measured separately: the behaviour-cloning model of this run
was overwritten (`train.py` now keeps each stage's model).

`models/goalnet_centre.pt` imitates the centre-aiming teacher (otherwise
trained the same way; log in `models/train_centre.log`). Offline: 98.8% lead
agreement, bearing error median 1.6°, 90th percentile 5.2° (2.0° and 7.1°
after behaviour cloning). Closed loop (`python -m vision_leaders.evaluate
models/goalnet.pt models/goalnet_centre_bc.pt models/goalnet_centre.pt
--rules post centre`):

| suite | perception | through each gate | runs with > 50% through all |
|---|---|---|---|
| default slalom | rule, aims at a lone post | 92 / 90 / 81% | 10 / 10 |
| | rule, aims at the centre | 98 / 96 / 91% | 10 / 10 |
| | `goalnet.pt` | 90 / 91 / 71% | 10 / 10 |
| | `goalnet_centre_bc.pt` (behaviour cloning only) | 98 / 96 / 90% | 10 / 10 |
| | `goalnet_centre.pt` | 98 / 96 / 91% | 10 / 10 |
| winding, 7 m | rule, aims at a lone post | 93 / 57 / 40 / 31 / 25% | 5 / 20 |
| | rule, aims at the centre | 98 / 68 / 41 / 30 / 33% | 6 / 20 |
| | `goalnet.pt` | 91 / 61 / 40 / 28 / 24% | 4 / 20 |
| | `goalnet_centre_bc.pt` | 98 / 40 / 31 / 10 / 19% | 1 / 20 |
| | `goalnet_centre.pt` | 95 / 57 / 46 / 19 / 15% | 3 / 20 |

On the slalom the new network matches its teacher and gets 8–20 points more
of the swarm through each gate than `goalnet.pt`. On the winding courses it
gets 95% through gate 1 but falls behind its teacher at the turns; DAgger
helps there (1 → 3 of 20 runs), but the gap to the teacher (6 of 20) remains.
With 20 courses and whole-swarm failures at turns, these counts are noisy.

### Tuned teacher (`aiming.py`, `evolve.py`)

Imitation can't beat its teacher, so the teacher was tuned on gate passage
first. `aiming.Aim` generalises the centre-aiming rule: agents off to one
side aim past the centre by `lateral` times their own offset from it, at a
point `through` metres past the gate line, and switch to the next gate once
its target is less than `next_margin` farther than the current one;
`goal_gain` and `beta` replace G and β. CMA-ES (`python -m
vision_leaders.evolve`, no cameras, about 3 min per generation on 22 cores)
ran 30 generations of 16 candidates, each generation on 12 fresh training
courses (slaloms with 0.5–1.5 m offsets, five-gate winding courses with turns
up to 90°, 7 m; seeds disjoint from the evaluation suites); fitness is the
mean fraction of the swarm through each gate. Log: `models/evolve.log`. The
search had not converged and ended with every parameter at a bound
(`models/aim_evolved.json`: lateral 1.5, through 3 m, next_margin 3 m,
G 12, β 0.1). On the same courses, its mean beat the centre rule in 14 of
the last 16 generations, by 7 points on average.

On the evaluation suites (teachers driving, no cameras; detached: agents
outside the largest group connected within 2 m at the end, mean / max):

| teacher | slalom: through each gate | runs | winding: through each gate | runs | winding detached |
|---|---|---|---|---|---|
| centre rule | 98 / 96 / 91% | 10 / 10 | 98 / 68 / 41 / 30 / 33% | 6 / 20 | 0 / 0 |
| tuned | 99 / 99 / 98% | 10 / 10 | 99 / 82 / 56 / 54 / 38% | 8 / 20 | 2.6 / 12 |
| tuned, β 0.5 | 100 / 100 / 97% | 10 / 10 | 100 / 87 / 61 / 55 / 45% | 9 / 20 | 1.4 / 10 |
| tuned aiming, G 4, β 0.5 | 98 / 96 / 93% | 10 / 10 | 99 / 73 / 52 / 49 / 38% | 7 / 20 | 0 / 0 |
| tuned, through 0 | 100 / 100 / 100% | 10 / 10 | 100 / 55 / 23 / 9 / 6% | 1 / 20 | 5.2 / 15 |
| tuned, lateral 0 | 98 / 98 / 95% | 10 / 10 | 97 / 72 / 52 / 46 / 28% | 6 / 20 | 1.7 / 9 |
| tuned, next_margin 0 | 99 / 99 / 98% | 10 / 10 | 99 / 79 / 55 / 55 / 34% | 7 / 20 | 3.2 / 11 |

The low β splits the swarm on winding courses (the fitness doesn't penalise
that), and β 0.5 does better there. With the motion model unchanged
(G 4, β 0.5), the tuned aiming alone does little on the slalom
(98 / 96 / 93%, against 98 / 96 / 91%) and gets 7 of 20 winding runs
(62% through on average, against 54%), with no agent detached; aiming past the gate line
(`through`) matters most once G is high. That teacher
(`models/aim_evolved_default_motion.json`) is the one the networks below
imitate.

A second search kept the motion model fixed (`--fix goal_gain=4 --fix
beta=0.5`), started from that teacher (`--init`), and widened the bounds that
the first search ended on (lateral up to 4, through and next_margin up to
6 m; the first search used 1.5, 3 and 3): 30 generations of 10 candidates on
16 courses each (`models/evolve_fixed.log`). It converged (step size 0.2 →
0.09) to lateral 3.8, through 2.2 m, next_margin 1.7 m
(`models/aim_evolved_fixed.json`), but is no better: on the evaluation
suites 99 / 96 / 92% (10 / 10) and 98 / 76 / 56 / 46 / 33% (6 / 20), and on
200 fresh training courses, paired with the first teacher, +0.5 ± 0.2
points on slaloms and −0.8 ± 1.2 on winding courses (centre rule: −1.6 and
−4.4). Within this aiming family, the motion model unchanged, the teacher
has plateaued at about 62% through on the winding suite.

That plateau is set by the sensing range, not the aiming. 19 of the 20
winding courses break `check_course`'s rule that the next gate's nearer post
lies within `gate_sense_range` of a point `gate_lookahead` past the previous
gate (turns above about 35° at 7 m spacing). Of the agents through gate k − 1
(teachers driving, 4 m range), the tuned teacher gets 95% through gate k when
the course meets that rule and 60% when it doesn't (centre rule: 89% and
55%). By turn: 95% after turns below 30°, 79% at 45–60°, 47% at 60–75° and
12% above 75°. Above 60°, 88% of the misses never came within 4 m of a post
of the gate (closest median 6.4 m), and in most of these runs no agent in the
swarm sensed it: the swarm carries on straight past. A longer sensing range
(teachers driving, motion model unchanged):

| teacher | gate sensing range | slalom: through each gate | runs | winding: through each gate | runs |
|---|---|---|---|---|---|
| centre rule | 4 m | 98 / 96 / 91% | 10 / 10 | 98 / 68 / 41 / 30 / 33% | 6 / 20 |
| | 5 m | 99 / 99 / 91% | 10 / 10 | 98 / 90 / 76 / 73 / 68% | 14 / 20 |
| | 6 m | 100 / 99 / 95% | 10 / 10 | 93 / 89 / 92 / 87 / 96% | 20 / 20 |
| | 8 m | 100 / 92 / 94% | 10 / 10 | 85 / 79 / 85 / 77 / 98% | 20 / 20 |
| tuned aiming, G 4, β 0.5 | 4 m | 98 / 96 / 93% | 10 / 10 | 99 / 73 / 52 / 49 / 38% | 7 / 20 |
| | 5 m | 100 / 98 / 93% | 10 / 10 | 99 / 95 / 86 / 81 / 88% | 17 / 20 |
| | 6 m | 100 / 98 / 96% | 10 / 10 | 93 / 90 / 91 / 88 / 96% | 20 / 20 |
| | 8 m | 100 / 92 / 94% | 10 / 10 | 86 / 81 / 85 / 80 / 96% | 20 / 20 |

The camera is not the limit: at 72 px over 180°, a post (0.3 m across)
still covers about 1.1 px at 6 m and 0.9 px at 8 m.

A network trained on the centre rule with a 6 m range
(`models/goalnet_centre90_r6.pt`: `--lone-post-aim centre --sense-range 6
--max-turn 90 --duration 450`; the training courses stay those of the 4 m
range; about 50 min) keeps up with it: offline 99.2% lead agreement, bearing
error median 1.2°, 90th percentile 3.7° (`models/train_centre90_r6.log`).
Evaluated with `--sense-range 6` (which only changes the rule's runs):

| suite | perception | through each gate | runs with > 50% through all |
|---|---|---|---|
| default slalom | centre rule, 6 m | 100 / 99 / 95% | 10 / 10 |
| | `goalnet_centre90_r6_bc.pt` (behaviour cloning only) | 100 / 98 / 94% | 10 / 10 |
| | `goalnet_centre90_r6.pt` | 100 / 98 / 93% | 10 / 10 |
| winding, 7 m | centre rule, 6 m | 93 / 89 / 92 / 87 / 96% | 20 / 20 |
| | `goalnet_centre90_r6_bc.pt` | 93 / 90 / 93 / 86 / 91% | 19 / 20 |
| | `goalnet_centre90_r6.pt` | 94 / 92 / 94 / 86 / 91% | 19 / 20 |

On the winding suite that is 91% through on average (teacher 91%,
`goalnet_aim90.pt` 60%, `goalnet.pt` 49%). DAgger adds little here: with
the next gate in view, the teacher-driven states already cover what the
network meets.

**Getting all of the swarm through.** Gate fractions hide that only 74% of
the agents pass every gate with the 6 m centre rule, and in none of the 20
winding runs do all 25 (`evaluate.py` now reports both). The `emergent_leaders`
gate options (sticky targets, loose alignment within 3.5 m of the target gate's
centre, post avoidance; see its README) raise the rule to 94% and 9 / 20.
`options.py` passes them to `train.py`, `evaluate.py` and `run.py`
(`--sticky-targets --loose-radius 3.5 --post-avoid 0.3`). With
`--loose-radius`, the network gets a fourth output, the probability of being
near its target gate's centre; network agents stop aligning when it reaches
0.5. `goalnet_r6_gateopts.pt` was trained on that teacher (otherwise as
`goalnet_centre90_r6.pt`; 65 min): offline 98.6% lead agreement, bearing error
median 2.1°, 90th percentile 9.9°, near accuracy 97.7%
(`models/train_r6_gateopts.log`, `models/eval_r6_gateopts.log`):

| suite | perception | through each gate | runs with > 50% through all | agents through every gate | runs with all 25 |
|---|---|---|---|---|---|
| default slalom | centre rule, with the options | 99 / 100 / 100% | 10 / 10 | 99% | 8 / 10 |
| | `goalnet_r6_gateopts_bc.pt` | 98 / 100 / 100% | 10 / 10 | 98% | 5 / 10 |
| | `goalnet_r6_gateopts.pt` | 99 / 100 / 100% | 10 / 10 | 99% | 7 / 10 |
| winding, 7 m | centre rule, 6 m, no options | 93 / 89 / 92 / 87 / 96% | 20 / 20 | 74% | 0 / 20 |
| | `goalnet_centre90_r6.pt`, no options | 94 / 92 / 94 / 86 / 91% | 19 / 20 | 75% | 0 / 20 |
| | centre rule, with the options | 99 / 100 / 97 / 99 / 98% | 20 / 20 | 94% | 9 / 20 |
| | `goalnet_r6_gateopts_bc.pt` | 96 / 94 / 79 / 82 / 72% | 15 / 20 | 63% | 0 / 20 |
| | `goalnet_r6_gateopts.pt` | 98 / 99 / 96 / 88 / 82% | 17 / 20 | 77% | 3 / 20 |
| | `goalnet_r6_gateopts.pt`, the teacher's near flag | 98 / 99 / 98 / 99 / 95% | – | 89% | 4 / 20 |
| | `goalnet_r6_gateopts.pt`, never loose | 93 / 90 / 89 / 86 / 78% | – | 65% | 0 / 20 |

(`goalnet_centre90_r6.pt` with sticky targets and post avoidance but no loose
alignment, which it can't predict: 66%, 0 / 20.) On the slalom the network
keeps up with its teacher. On the winding suite it falls behind at the later
gates, and the near output is most of the gap: with the teacher's exact near
flag (the network still choosing lead and bearing) it gets 89% of the agents
through every gate, without loose alignment 65%. In closed loop the network
and the teacher agree on only 86% of the agent-steps either of them flags as
near (97.7% offline, over all images). DAgger matters here (63% → 77%).
Per course, the network's 77% is two kinds of run: in 17 of 20, 19–25 agents
pass every gate (all 25 on seeds 6, 9 and 17); in 3 (seeds 11, 12, 19) the
whole swarm misses gate 4 or 5.

Sticky targets need a memory the image doesn't have, so the network can take
its previous output as an input (`GoalNet(memory=True)`, `train.py
--memory`): its previous lead and bearing, the bearing turned by how far the
agent has turned since. It learns to copy it. The teacher's lead almost never
changes from one step to the next, and its bearing is almost exactly the
previous one turned, so copying fits the data (offline 99.9% lead agreement,
bearing error median 1.0°) but never starts a lead: behaviour cloning alone
got no agent through any gate. Feeding the memory only to the bearing (as now)
didn't help, since the bearing at the start of a lead (memory zero) stays
poorly trained, off by about 25°, and the network then copies its own error
(after DAgger, winding 59% through every gate, 3 / 20; models
`goalnet_r6_gateopts_memory*.pt`). Without memory the network leads from what
it sees; it can't keep a target whose posts it no longer sees well, which so
far doesn't show.

**Generalisation.** `goalnet_r6_gateopts.pt` was trained on 4 m wide gates,
winding courses of five gates 6–8 m apart with turns up to 90°, and slaloms
with offsets up to 1.5 m. On other courses (rule and network both with the
gate options; agents through every gate, runs with all 25 in brackets; 20
random courses each, 10 starts for the fixed shapes):

| course | rule | `goalnet_r6_gateopts.pt` | `goalnet_r6_varied.pt` | `goalnet_r6_varied_large.pt` | `goalnet_r6_gateopts.pt` vs teacher, teacher driving: bearing error median / 90th pct | near agreement where flagged |
|---|---|---|---|---|---|---|
| winding, as evaluated | 94% (9) | 77% (3) | 66% (0) | 65% (3) | 2.1° / 7.7° | 93% |
| gates 3 m wide | 71% (0) | 47% (0) | 52% (0) | 49% (0) | | |
| gates 2.5 m wide | 49% (0) | 25% (0) | 33% (0) | 34% (0) | 8.8° / 37° | 89% |
| gates 2 m wide | 28% (0) | 4% (0) | 15% (0) | 12% (0) | | |
| gates 5 m apart | 92% (7) | 43% (1) | 50% (1) | 50% (1) | 4.8° / 35° | 80% |
| gates 10 m apart | 14% (1) | 13% (0) | 14% (0) | 13% (0) | | |
| 10 gates | 90% (4) | 61% (0) | 61% (0) | 50% (0) | 2.3° / 8.7° | 93% |
| turns up to 120° | 83% (2) | 66% (2) | 54% (1) | 53% (1) | 2.2° / 8.9° | 92% |
| U-turn, 4 × 45° | 98% (6) | 93% (1) | 92% (0) | 90% (2) | | |
| zigzag, ±60° | 96% (3) | 71% (0) | 50% (0) | 70% (0) | 2.5° / 9.5° | 90% |
| slalom, 2.5 m offsets, 5 gates | 55% (0) | 0% (0) | 16% (0) | 8% (0) | 3.3° / 38° | 84% |

Two of the limits are the base model's. Beyond the 6 m sensing range (gates
10 m apart) the rule loses the course too, and narrow gates don't fit the
swarm (25 agents about 1 m apart; the rule drops to 28% at 2 m). The
network falls further behind in two ways. With narrow gates, close gates and
wide slaloms, it misreads the scene: with the teacher driving, a tenth of its
bearings are off by 35° or more, probably aiming at the wrong pair of posts.
Broader training courses should fix that. On the zigzag, 10 gates and 120°
turns it reads the scene as well as on its training courses, and loses
agents in closed loop, gate by gate.

`goalnet_r6_varied.pt` was trained on varied courses
(`--varied-courses --duration 600 --bc-runs 60 --dagger-runs 30`: gates
2.5–4 m wide and 5–8 m apart, slaloms of 3–5 gates offset up to 2.5 m,
winding courses of 4–7 gates; about 2 h), `goalnet_r6_varied_large.pt` the
same way with a larger network (`--channels 32 64 64 --hidden 256`: 1.24 M
parameters against 0.16 M; about 4 h). The runs vary a lot: one standard
error of a network's share through every gate is 5–12 points (rule 1–3,
except 120° turns and 10 m spacing: 6–8). All networks ran the same courses
and starts, so per course (paired difference ± standard error, points):

| course | varied − 4 m | large − varied |
|---|---|---|
| winding, as evaluated | −10 ± 10 | −1 ± 12 |
| gates 3 m wide | +6 ± 5 | −3 ± 3 |
| gates 2.5 m wide | +9 ± 4 | +1 ± 4 |
| gates 2 m wide | +11 ± 2 | −3 ± 3 |
| gates 5 m apart | +6 ± 6 | +0 ± 7 |
| 10 gates | −1 ± 11 | −11 ± 9 |
| turns up to 120° | −12 ± 8 | −1 ± 11 |
| zigzag, ±60° | −21 ± 20 | +20 ± 15 |
| slalom, 2.5 m offsets, 5 gates | +16 ± 9 | −8 ± 13 |

Varied courses help with narrow gates; nothing else is clear of the noise.
On the default slalom all three get 98% (6–7 / 10 runs with all 25).

The varied network fits its teacher worse offline (bearing error 90th
percentile 22.6°, against 9.9°). Mostly not because the image doesn't show
the teacher's target: with the teacher driving (winding, zigzag, 5 m
spacing, 2.5 m gates, wide slalom; 10 runs each), 2–8% of its leads keep an
earlier target where a fresh choice would pick another gate or none. On
these both networks are far off (median 80–90°), mostly towards the fresh
choice, but they hold only about 30% of the errors above 30°. The rest fall
on fresh targets, which the image does determine; there the varied network
gained where the 4 m one was weak (2.5 m gates: 3.4% against 11.4% of
bearings off by more than 30°) and lost where it was strong (winding: 2.6%
against 1.0%; zigzag: 3.3% against 1.2%). The larger network fits better
(16.0°; 11.2° after behaviour cloning alone, before the harder DAgger states
are added) but does no better on the courses. So neither the courses nor the
network size close the gap to the rule, which holds everywhere outside the
base model's own limits (10 m spacing): the losses come in closed loop.

**RL fine-tuning** (`rl.py`). Since the losses come in closed loop, the
network was fine-tuned in closed loop with PPO, starting from
`goalnet_r6_gateopts.pt`. The network decides every 10 steps (0.5 s;
`--decide-every`, also in `evaluate.py` and `run.py`: in between, leaders
keep their goal direction in the world frame; this costs nothing on the
winding suite, 78% against 77%, and makes evaluation about 10 times faster).
It acts stochastically: an agent leads with the predicted probability, aims
along the predicted bearing plus Gaussian noise (learned standard deviation,
from 5.7°) and is near with the predicted near probability. Each agent gets
+1 per gate passed and −1 per gate missed (crossed outside the posts, or
skipped by passing a later gate), −1 at the end for each gate neither passed
nor missed, plus the swarm's mean reward. A critic on privileged state (the
next two gates in the body frame, the share of the swarm through the next
one, the agent's offset from the centroid, its last decision, time and gates
left) gives GAE advantages. Each iteration runs 20 episodes on training
courses (about 360,000 decisions).

The first run (`--lr 1e-4`, 30 iterations, about 75 min; log
`models/rl_r6.log`) peaked on the 20 winding evaluation courses at iteration
6 (84% through every gate, against 78% at the start), then got steadily
worse: 70% at iteration 9, 43% at iteration 30, with the return on the
training courses falling too (about 7 to 5). The KL check only ran at the
end of each epoch (about 350 minibatch steps), so updates often overshot the
KL target several times over; `rl.py` now stops an update mid-epoch. On 60
fresh winding courses (seeds 100–159, paired per course against the starting
network) the selected checkpoint is no better:

| network | through each gate | agents through every gate | runs with all 25 | vs start |
|---|---|---|---|---|
| `goalnet_r6_gateopts.pt` (start) | 97 / 96 / 94 / 93 / 90% | 83.5 ± 3.2% | 9 / 60 | |
| `goalnet_r6_rl_it3.pt` | 97 / 93 / 90 / 82 / 81% | 76.3% | 8 / 60 | −7.3 ± 4.7 |
| `goalnet_r6_rl_it6.pt` (= `goalnet_r6_rl.pt`) | 97 / 96 / 97 / 96 / 92% | 83.2% | 8 / 60 | −0.3 ± 3.2 |
| `goalnet_r6_rl_it9.pt` | 97 / 95 / 93 / 92 / 90% | 81.6% | 10 / 60 | −1.9 ± 3.5 |
| `goalnet_r6_rl_it30.pt` | 92 / 81 / 68 / 56 / 51% | 37.8% | 1 / 60 | −45.7 ± 4.9 |

Its 84% on the evaluation courses came from picking the best of ten
checkpoints on those same courses.

A second run with smaller steps (`--lr 3e-5`, the KL check mid-epoch; log
`models/rl2_r6.log`, models `goalnet_r6_rl2*.pt`) stayed stable (KL at or
below its target, under 4% of ratios clipped, return flat at 6–8) but didn't
improve either: on the evaluation courses 70–82% through every gate, against
78% at the start, and on the 60 fresh courses iteration 12 (its best on the
evaluation courses) got 77.6% (−5.9 ± 4.0 points against the start),
iteration 24 80.7% (−2.8 ± 4.1) and iteration 30 79.9% (−3.7 ± 3.7). The
signal is weak against the noise: the share of agents through every gate in
an iteration's 20 training episodes ranges from 74% to 95% with the courses
drawn, more than any trend in the return. So with this reward and batch size,
RL doesn't beat imitation; larger batches, rewarding agents only for their
own gates, or a cloning loss on the teacher's data to anchor the network
would be the next things to try.

Finer rewards (`--progress-weight`: per gate spacing an agent closes towards
the centre of its current gate, each decision interval; `--centre-weight`: a
bonus at each pass, falling from the centre to 0 at a post; `--time-penalty`:
a cost per interval while an agent has gates left) pay out in 86–92% of the
intervals instead of 1%. Three runs (`--lr 3e-5 --iterations 24`, logs
`models/rl_{prog,full,fullteam}_r6.log`) stayed stable but got worse on the
60 fresh courses, the selected checkpoints (best on the evaluation courses)
and the last ones alike:

| rewards | checkpoint | agents through every gate | runs with all 25 | vs start |
|---|---|---|---|---|
| progress 1, own rewards only | it15 | 77.9% | 5 / 60 | −5.6 ± 3.7 |
| | it24 | 78.6% | 10 / 60 | −4.9 ± 3.8 |
| + centre 0.5, time 0.002 | it21 | 79.6% | 12 / 60 | −3.9 ± 3.6 |
| | it24 | 76.9% | 9 / 60 | −6.7 ± 3.6 |
| + the swarm's mean (team weight 1) | it21 | 77.1% | 8 / 60 | −6.5 ± 4.5 |
| | it24 | 78.9% | 6 / 60 | −4.7 ± 3.7 |

Each loss is within about 1.5 standard errors, but all six point the same
way. It isn't the switch from the stochastic policy RL trains to the
deterministic one evaluated: sampling actions as in training, the start gets
82.3% and two fine-tuned networks 4.4 ± 3.7 and 6.2 ± 3.1 points less. The
20-course evaluation during training doesn't track this (`prog` scored 61%
there at iteration 24 and 86% at iteration 15).

**Free gate leaders** (`gate_leader_free`, `--free-leaders`): agents with a
gate target neither attract to nor align with their neighbours (repulsion
and post avoidance stay), so they can steer for the gate centre unhindered.
On the 60 fresh courses, without fine-tuning:

| perception | through each gate | agents through every gate | runs with all 25 |
|---|---|---|---|
| rule | 99 / 98 / 99 / 98 / 99% | 93.9% | 15 / 60 |
| rule, free gate leaders | 94 / 99 / 97 / 96 / 95% | 88.1% (−5.7 ± 2.1) | 3 / 60 |
| `goalnet_r6_gateopts.pt` | 97 / 96 / 94 / 93 / 90% | 83.5% | 9 / 60 |
| same, free gate leaders | 86 / 95 / 94 / 94 / 93% | 82.9% (−0.7 ± 3.6) | 0 / 60 |

For the network, free leaders trade the runs in which the whole swarm misses
a late gate for a few agents lost at gate 1 in every run (the standard error
halves, 3.2 → 1.6, and no run gets all 25 through).
Fine-tuning with free gate leaders (rewards as `fullteam` above; log
`models/rl_free_r6.log`) was the steadiest run (76–84% on the evaluation
courses) but doesn't recover gate 1: on the 60 fresh courses, also with free
leaders, iteration 15 (its best) got 80.4% (−2.5 ± 1.9 against the network
before fine-tuning) and iteration 24 82.3% (−0.6 ± 1.0), gate 1 86 → 88%.

To give the gradient more signal, a last run trained on winding courses only
(`--winding-only`: the slaloms, half the default mix, are passed by 99%
anyway) with three times the episodes (`--episodes 60 --batch 4096 --lr
1e-4 --iterations 21`, rewards as `full`; log `models/rl_wind_r6.log`, about
3 h). The share through every gate in an iteration's training episodes then
stays within 73–83% (74–95% before), and every update stopped at the KL
target, but the return rose only slightly (7.1 on average over iterations
1–6, 7.7 over 13–21). On the 60 fresh courses: iteration 18 (86.6% on the
evaluation courses, its best) 80.3% (−3.3 ± 3.8), iteration 21 79.7%
(−3.9 ± 3.2). So far no RL variant improves on imitation.

To check whether this RL can improve a policy at all, a damaged copy of the
network had every predicted bearing turned 10° to the left (the two bearing
rows of its last layer rotated; on the 60 fresh courses 66.1% through every
gate, −17.5 ± 4.8; turned 20°: 35.9%). The fix is the simplest possible, the
same 10° back for every decision. Trained as the winding-only run for 12
iterations (log `models/rl_bent10_r6.log`), it barely moves: the mean turn
against the original network, on 20 000 stored leader images, is +9.98° after
the first update, +9.18° at iteration 6, +9.24° at 9 and +9.47° at 12. With
the bearing noise at 5.5° and the KL target, one update could move every
bearing by about 1°. On the fresh courses iteration 9 got 70.7% (+4.7 ± 4.7
against the damaged start) and iteration 12 68.1% (+2.1 ± 4.4), both within
noise. The gradient estimate is too noisy for this setup to fix even a
constant 10° error, so the failed fine-tuning runs above say little about
what the network could still gain.

Why so noisy: a single agent's bearing hardly steers it. Forking 20 fresh
courses (network `goalnet_r6_turn90.pt`, see below) at 40, 80 and 120 s and
continuing each fork without noise and with bearing noise, the agents drift
from the noise-free fork by 3 mm after 5 s and 2.8 cm after 20 s with
5.7° fresh at every decision (as in training), 5 mm and 4.4 cm with that
offset held per agent, and 1.5 and 10.5 cm with 17° held; after 20 s at
most 1.3% of the agents have passed a different number of gates (agents
move at most 0.1 m/s; 85% were leaders). Attraction and alignment dominate
the steering, so holding the noise over time (rather than drawing it anew
each decision) would strengthen the signal by less than a factor of two. A
bias shared by every agent for a whole run does show: the 10° turn costs
17.5 points.

**Where the network loses agents.** On the same 60 fresh courses the rule
(deciding every step) gets 93.9% of the agents through every gate (15 / 60
runs all 25), the network 83.5%. Handing the network some of the teacher's
outputs, computed at each of its decisions (it still decides every 10 steps):

| network with the teacher's | agents through every gate | vs network |
|---|---|---|
| — (deciding every step instead) | 80.4% | −3.1 ± 4.1 |
| near flag | 75.9% | −7.7 ± 3.5 |
| lead | 80.8% | −2.7 ± 3.2 |
| bearing (where the teacher leads) | 82.7% | −0.8 ± 3.6 |
| lead and near | 87.7% | +4.2 ± 2.5 |
| bearing and near | 85.7% | +2.2 ± 4.1 |
| lead and bearing | 90.9% | +7.3 ± 2.7 |
| lead, bearing and near | 91.9% | +8.4 ± 3.3 |
| lead and bearing only where the teacher's target is sticky | 86.5% | +2.9 ± 2.6 |
| no lead where the teacher wouldn't lead | 82.0% | −1.5 ± 3.3 |
| lead and bearing where the network's bearing is > 15° off | 89.1% | +5.5 ± 2.6 |
| lead and bearing where it is within 15° | 79.3% | −4.2 ± 3.6 |

So the gap is in who leads and where to, the near output is fine, and it is
the large bearing errors that cost agents. With the network driving (20 of
the courses), 4.7% of the bearings of agents both lead are more than 15° off
(median error 2°). They are of two kinds:

- *Sticky targets*: 3.9% of the teacher's leads are held only by stickiness
  (the rule without it would aim elsewhere or nowhere); there 71% of the
  network's bearings are more than 15° off (median 37°). The agent is beside
  or past the gate's line of approach, and in 84% of these the target centre
  is behind it, outside the 180° camera; in 25% neither post is visible.
- *Close and from the side*: the other large errors happen close to the gate
  (median 1.8 m against 3.0 m) and far off its axis (median 46° against 20°),
  and in 77% the camera shows only one of the target's posts (8% for the
  bearings within 15°).

The network also leads where the teacher doesn't in 2.4% of agent-decisions
(mostly 6–9 m before the next gate, just beyond the teacher's 6 m range),
which doesn't matter.

Five more DAgger rounds with the network deciding every 10 steps, as it
drives (`train.py --init models/goalnet_r6_gateopts.pt --winding-only
--max-turn 90 --duration 450 --bc-runs 20 --dagger-iters 5 --dagger-runs 30
--decide-every 10`; 1.5 M images, 50 min; `models/train_r6_d10.log`),
shrink those errors somewhat (non-sticky > 15°: 4.7 → 3.7%; sticky: 71 →
62%; false leads 2.4 → 1.8%) but not the gap: `goalnet_r6_d10.pt` gets 83.8%
(+0.3 ± 3.6; the DAgger checkpoints 78.1–83.3%). What is left is mostly
what the camera can't show: a target behind the agent, or a gate of which it
sees one post.

**A teacher the camera can follow.** Sticky targets behind the agent can't
simply go: dropping a sticky target once its centre is more than 90° from
the heading costs the rule 14–17 points (60–90°; deciding every step or every
10), dropping it once no post is within 80–90° 11–13 points, and once the
centre is beyond 120° 7 points. Those agents are the ones swept past the gate
that the rule brings back. Instead, `emergent_leaders`' new
`gate_sticky_half_angle` (`--sticky-half-angle 90`) keeps the target but
aims at it along the edge of the camera's view, on its side, so the agent
turns towards where the gate left the view. On the 60 fresh courses (rule
deciding every 10 steps, as the networks): 92.1% through every gate against
94.2% (−2.1 ± 0.7; 75°: −2.9, 60°: −3.5).

The same DAgger continuation as above, from `goalnet_r6_d10.pt` on that
teacher (`goalnet_r6_turn90.pt`, `models/train_r6_turn90.log`), gets 86.8%
(11 / 60 runs all 25; +3.3 ± 3.1 against `goalnet_r6_gateopts.pt`, +3.0 ±
3.5 against `goalnet_r6_d10.pt`; its DAgger checkpoints 76.9, 78.7, 85.1,
84.9%), and 3 runs below half through every gate against 5 and 6. Offline,
the bearing's 90th percentile error drops to 7.4° (8.4° on the old teacher).
In closed loop, sticky targets aimed at the view's edge with a post of the
gate in view now get a median error of 11° (37° before), but in the 37%
where no post is in view, 96% of the bearings are more than 15° off: the
teacher still senses the gate, the camera doesn't.
Dropping those targets too (a sticky target goes once no post of it is
within 90° and 6 m; otherwise as above) costs the rule 9.4 ± 3.0 points
(82.7%), so the teacher keeps them. Three more DAgger rounds on top of
`data/turn90` (2.3 M images; `goalnet_r6_turn90b.pt`,
`models/train_r6_turn90b.log`, about 2 h) bring the offline bearing error
down to a median of 1.6°, 90th percentile 6.9°, but not the share through
every gate: 86.3% (+2.8 ± 2.7 against `goalnet_r6_gateopts.pt`; its
checkpoints 82.6% and 85.9%). The network has levelled off about 6 points
below its teacher (92.1%), close to what the agents that lose their gate
from view cost.

**Tuning whole-swarm settings.** Since one agent's bearing hardly changes
anything but a change every agent makes for a whole run does,
`tune.py` searches a handful of settings shared by the swarm with CMA-ES
(population 8, 24 fresh training courses per generation shared by all
candidates, winding courses as evaluated on seeds disjoint from the fresh
60; a run stops once every agent has passed or none has led for 60 s;
about 13 min per generation). `controller` tunes settings around the
network, kept in a JSON file: the lead and near thresholds, the leaders'
`goal_gain` (a motion-model parameter, 4 by default), and a bearing offset
and scale; `weights` an affine change of the network's last layer.

As a check, controller tuning from the network turned by 10° found a bearing
offset of −7° (scale 1.24) and a goal gain of 5.5 within four generations:
87.6% on the fresh courses against 66.1% (+21.5 ± 4.1; 21 / 60 runs all 25).
From `goalnet_r6_turn90.pt` (`models/tune_controller_turn90.log`, 15
generations), on the 60 fresh courses:

| | through each gate | agents through every gate | runs with all 25 |
|---|---|---|---|
| `goalnet_r6_turn90.pt` | 98 / 95 / 95 / 95 / 93% | 86.8% | 11 / 60 |
| tuned, generation 8 (`models/tuned_turn90_gen8.json`: goal gain 6.05, bearing × 1.24 − 1.0°, lead threshold 0.45, near 0.41) | 99 / 98 / 99 / 99 / 100% | 96.5% (+9.7 ± 2.0) | 40 / 60 |
| tuned, generation 15 (`models/tuned_turn90.json`: goal gain 10, the bound; bearing × 1.24 − 5.0°, lead 0.33, near 0.39) | 98 / 99 / 98 / 98 / 96% | 95.7% (+8.9 ± 3.4) | 49 / 60 |
| rule, goal gain 4 | 99 / 98 / 99 / 98 / 99% | 93.9% | 15 / 60 |
| rule, goal gain 6 | 100 / 99 / 99 / 99 / 100% | 97.5% | 41 / 60 |
| rule, goal gain 10 | 99 / 99 / 98 / 97 / 97% | 95.5% | 45 / 60 |

Most of the gain is the goal gain, and it helps the rule as much (gain 6
against 4: +3.7 ± 0.8). At the same gain the tuned network matches the rule
(generation 8 against the rule at 6: −1.0 ± 1.3; generation 15 against the
rule at 10: +0.1 ± 1.9): with leaders that follow their goal more strongly,
the network's misreadings no longer cost agents.

Weights tuning at the default goal gain (`models/tune_weights_turn90.log`,
15 generations) found nothing that lasts: its last generations led the
untuned network on their training courses (+2.5 to +8.7 points), but the
result (`goalnet_r6_turn90_tuned.pt`: lead bias +1.7 and lead row × 1.67,
near bias −0.9, bearing turned −3°) gets 85.8% on the fresh courses (−1.0 ±
3.3). At goal gain 4 the network's last layer has little left to gain.

### Goal gain 6 and where agents are still lost

The gate options now set the leaders' goal gain to 6 (`--goal-gain`;
`ModelParams` keeps the reference's 4, and a tuned teacher, `--aim`, keeps
its own). The results above, and the commands before `goalnet_r6_gain6.pt`
under Usage, were at 4: pass `--goal-gain 4` to reproduce them. At 4,
leaders turn at most 0.2 rad/s towards their goal (k2 · goal_gain) and,
before the loose radius frees them, lose the tug-of-war with the whole
swarm's alignment (up to 0.5 · 24 = 12): with the swarm straight on and the
gate 90° off, a leader settles about 18° out of line (27° at 6, 40° at 10).

Retraining at gain 6 (`goalnet_r6_gain6.pt`: from `goalnet_r6_turn90.pt`,
as `turn90`, the teacher at gain 6; `models/train_r6_gain6.log`) and tuning
the controller around it with the gain held at 6 (`tune controller --fix
goal_gain`; `models/tune_controller_gain6.log`) added nothing; on the 60
fresh courses, all at gain 6:

| | through each gate | agents through every gate | runs with all 25 |
|---|---|---|---|
| `goalnet_r6_turn90.pt` | 99 / 98 / 97 / 97 / 96% | 93.7% | 25 / 60 |
| `goalnet_r6_gain6.pt` | 99 / 97 / 96 / 97 / 97% | 92.6% (−1.1 ± 2.2) | 27 / 60 |
| `models/tuned_gain6.json` (bearing × 1.15 + 1.8°, lead 0.48, near 0.52) | 99 / 98 / 97 / 99 / 99% | 94.8% (+1.1 ± 1.4) | 25 / 60 |
| `models/tuned_turn90_gen8.json` | 99 / 98 / 99 / 99 / 100% | 96.5% | 40 / 60 |
| rule | 100 / 99 / 99 / 99 / 100% | 97.5% | 41 / 60 |

The images and labels hardly change with the gain (lead accuracy 99.0%,
median bearing error 1.5°, as `turn90`'s), so the network had nothing new to
learn. `tuned_turn90_gen8.json` stays the best network, level with the rule.

Where the rule and that network still lose agents (each agent's first
missed gate, sorted by what happened; the main group is the largest set of
agents linked within the 2 m sensing range):

| | lost agents (courses) | went round a post | split from the group | stayed with a group that stalled |
|---|---|---|---|---|
| rule | 37 (19 / 60) | 30, while in the main group (87%) | 2, lone leaders | 5, on one course |
| `tuned_turn90_gen8.json` | 52 (20 / 60) | 44 (95%) | 4, lone leaders or pairs | 4 |

The two lose agents on mostly the same courses (13 of their 19 and 20). Apart
from two courses where the network takes a whole group past the gate at an
angle (106: all 25; 136: 6; the rule also loses 8 on 106), what is left is a
straggler or two per course: an agent on the edge of the group, crossing
the gate's line some 25–30 s after the first agent, when most of the group
is through, about 0.6 m outside a post's centre (0.4 m past its edge), most
often at the second gate (the first turn). With the rule, most of them
(64–73%) are no longer aiming at that gate then: a gate is a target only
while its centre is within 90° of the heading, and next to the gate it no
longer is, while the swarm, which they align with, already turns for the
next gate. Neither of two cohesion changes helps the rule: aligning only
with neighbours within 2 m (`local_alignment`) 93.1% (−4.4 ± 1.2), followers
spaced closer (σ 0.6) 91.3% (−6.2 ± 2.5). The network inherits these losses
from its teacher.

Nor do two targeting changes to the rule, tried and removed again (commit
c26d04e has them): (a) a gate stays a target while a post of it is in
front and its line is ahead, (b) a sticky target gives way to a nearer
gate whose line is ahead. Most stragglers that go round a post are leaders
locked onto the next gate (14 of 22 on eleven of the courses; 5 aim at the
gate they miss), but letting the gate beside them take over doesn't bring
them through: on the 60 fresh courses, the rule at gain 6 with (a) 96.9%
(−0.6 ± 0.4), (b) 97.3% (−0.3 ± 0.5), both 96.3% (−1.3 ± 0.5), both with
the 90° view edge turn of the networks' teacher 97.2% (−0.3 ± 0.5).

| suite | perception | through each gate | runs with > 50% through all |
|---|---|---|---|
| default slalom | centre rule | 98 / 96 / 91% | 10 / 10 |
| | tuned teacher | 98 / 96 / 93% | 10 / 10 |
| | `goalnet_aim.pt` (training turns ≤ 45°) | 98 / 97 / 92% | 10 / 10 |
| | `goalnet_aim90_bc.pt` (turns ≤ 90°, behaviour cloning only) | 98 / 97 / 92% | 10 / 10 |
| | `goalnet_aim90.pt` (turns ≤ 90°) | 98 / 96 / 91% | 10 / 10 |
| winding, 7 m | centre rule | 98 / 68 / 41 / 30 / 33% | 6 / 20 |
| | tuned teacher | 99 / 73 / 52 / 49 / 38% | 7 / 20 |
| | `goalnet_aim.pt` | 98 / 53 / 40 / 19 / 11% | 2 / 20 |
| | `goalnet_aim90_bc.pt` | 98 / 57 / 41 / 28 / 24% | 2 / 20 |
| | `goalnet_aim90.pt` | 98 / 76 / 52 / 40 / 34% | 6 / 20 |

`goalnet_aim.pt` was trained like the others, on winding courses with turns
up to 45°; the winding suite has turns up to 90°. On the states it visits
there, it agrees with its teacher at gate 1 and after turns below 45° (misses
1.3–1.7% of the teacher's leads, bearing error median 1.0–1.3°), but not
after sharper turns (misses 5–7%, median 17–31°). `goalnet_aim90.pt` was
trained with `--max-turn 90 --duration 450` (winding training courses with
five gates 6–8 m apart, turns up to 90°; about an hour): offline 99.1% lead
agreement, bearing error median 2.5°, 90th percentile 9.0°. It is the first
network that keeps up with its teacher on the winding suite (60% through on
average, against 62% for the teacher, 54% for the centre rule and 49% for
`goalnet.pt`); DAgger matters here (2 → 6 of 20 runs). Part of the gain over
`goalnet_centre.pt` may come from the sharper training turns rather than the
tuned teacher; a centre-teacher network trained with `--max-turn 90` would
tell.

Confidence weighting (`python -m vision_leaders.evaluate models/goalnet.pt
--goal-weighting threshold confidence`) makes no clear difference:

| suite | goal weight | through each gate | runs with > 50% through all | agent-steps with 0.05 < q < 0.95 |
|---|---|---|---|---|
| default slalom | 1 if q ≥ 0.5 | 90 / 91 / 71% | 10 / 10 | 8.8% |
| | q | 91 / 91 / 76% | 10 / 10 | 8.0% |
| winding, 7 m | 1 if q ≥ 0.5 | 91 / 61 / 40 / 28 / 24% | 4 / 20 | 5.6% |
| | q | 91 / 58 / 39 / 23 / 15% | 3 / 20 | 6.3% |

The network is unsure for only 6–9% of agent-steps, so q mostly sits near 0
or 1 and both weightings act alike. It was trained on hard labels (would the
rule lead or not), so q estimates that probability; it says nothing about
how reliable the predicted bearing is.

A graded pull doesn't help even with the rule's perfect sensing. Gate
leaders were weighted by distance to the target (γ = 1 − d / 4 m), by a fade
over the outer half of the sensing range (full within 2 m of the nearest
post, 0 at 4 m), or by posts seen (0.5 for a lone post), with the goal gain
G either unchanged or raised so the mean pull matches the binary rule
(runs with > 50% through all gates, slalom / winding):

| goal weight of gate leaders | G = 4 | G raised to match the mean pull |
|---|---|---|
| 1 (binary, as now) | 10 / 10, 5 / 20 | – |
| 1 − d / 4 m (mean 0.41) | 4 / 10, 0 / 20 | 5 / 10, 2 / 20 (G 9.8) |
| fade over 2–4 m (mean 0.70) | 5 / 10, 0 / 20 | 4 / 10, 1 / 20 (G 5.8) |
| 0.5 for a lone post (mean 0.75) | 8 / 10, 2 / 20 | 9 / 10, 2 / 20 (G 5.3) |

A weaker binary pull keeps the slalom (G 1.6: 10 / 10; G 2.8: 9 / 10) but
loses winding runs (1 / 20 and 3 / 20). So down-weighting the first, far
sightings of a gate is what hurts: the swarm starts turning late, and a
stronger pull close to the gate doesn't make up for it. A confidence that
grows as the gate approaches (e.g. soft labels by distance) would do the
same.

Videos (agent 14's camera below the arena; network leaders are drawn as
gate-centre leaders, since the network doesn't say how many posts it sees):

- `videos/network_slalom.mp4`: default slalom, seed 0; 23 / 23 / 15 agents
  through.
- `videos/network_winding.mp4`: the winding course of
  `emergent_leaders/videos/gates_winding.mp4` (seed 5, 7 m); 24 / 20 / 22 /
  23 / 23 through, against 23 / 17 / 24 / 25 / 20 with the rule.

```sh
python -m vision_leaders.run --model models/goalnet.pt --gates 3 --seed 0 --duration 320 \
    --camera-agent 14 --video videos/network_slalom.mp4
python -m vision_leaders.run --model models/goalnet.pt --gates 5 --course winding --gate-spacing 7 \
    --seed 5 --duration 440 --camera-agent 14 --video videos/network_winding.mp4
```

### Full behaviour from the camera (`full.py`)

Here the network replaces the whole rule, not just the goal direction:
every agent runs the same `MotionNet` on its own camera image, and its two
outputs, forward speed u and turn rate w, drive the agent directly. Nothing
else is shared, so the swarm runs fully distributed. The network clones the
rule's (u, w) (`Simulation.rule_commands`; `commands()` is what drives a
step, and `FullSimulation` overrides it).

- **Teacher:** the rule with local alignment (agents align with the
  neighbours within 2 m only, so every term of the force comes from the
  agent's surroundings), goal gain 6 and the gate options G. On the 60
  held-out winding courses it gets 93.4 ± 1.3% of the agents through every
  gate (24 / 60 runs all 25), against 97.5% with the usual global alignment.
- **Camera:** the usual 180° one, with `agent_ring`: agents show the side of
  them facing the camera by colour (red and green offsets of ±0.35 for the
  cosine and sine of that angle; blue 0.5 marks agents), so an image tells
  which way neighbours face. Neighbours behind the agent, which the rule's
  spacing still counts, are out of view.
- **Labels:** the rule drives at u_max 94% of the time; its turn rate is
  mostly small (|w| median 2°/s, 90th percentile 10°/s) with rare large
  turns near posts (99th 32°/s, 99.9th 121°/s). The w output is scaled by
  0.2 rad/s; the loss is Huber on u / u_max and w / 0.2 rad/s.
- **Training:** behaviour cloning on 20 teacher-driven runs, then DAgger
  rounds of 30 network-driven runs on random winding training courses (five
  gates 6–8 m apart, turns up to 90°), every agent's image stored every 1 s
  (2 s from round 6 on) with the rule's (u, w).

Cloning alone fails: on the teacher's own states the network barely learns
the turn rate (correlation 0.26) and gets 27.1% through every gate. DAgger
fixes that, but the score then swings from round to round while the
validation loss falls steadily, so checkpoints were picked on 60 separate
validation courses (seeds 200–259, `evaluate --seeds 200 60`) and only the
picks scored on the held-out ones. On the validation courses (teacher
95.3%):

| network | stages | through every gate |
|---|---|---|
| small: channels 16 32 32, hidden 128 (0.31M parameters) | rounds 5–10 | 78.3–88.7% |
| large: channels 32 64 128, hidden 256 (2.45M parameters), fit on all 2.7M images of the small one's rounds, then 5 rounds of its own | fit and rounds 1–5 | 88.2–91.1% |

The larger network is mainly steadier. On the 60 held-out courses:

| network | through each gate | agents through every gate | runs with all 25 | vs teacher |
|---|---|---|---|---|
| teacher (rule, local alignment) | 99 / 97 / 96 / 96 / 95% | 93.4 ± 1.3% | 24 / 60 | |
| small, round 5 (`motionnet.pt`) | 96 / 96 / 95 / 89 / 78% | 73.8% | 9 / 60 | −19.6 ± 4.2 |
| small, round 7 (`motionnet_more_dagger2.pt`, picked) | 93 / 92 / 90 / 90 / 90% | 86.5% | 4 / 60 | −6.9 ± 2.2 |
| large, round 2 (`motionnet_big_dagger2.pt`, picked) | 93 / 94 / 92 / 93 / 95% | 89.3% | 14 / 60 | −4.1 ± 1.9 |
| large, round 5 (`motionnet_big.pt`) | 95 / 95 / 91 / 93 / 93% | 88.1% | 14 / 60 | −5.3 ± 2.4 |

Unlike the small network's, the large one's share no longer falls off at
the later gates. Training took 136 + 201 min (small) and 577 min (large) on
the CPU.

**RL fine-tuning** (`full_rl.py`). PPO from `motionnet_big_dagger2.pt`: the
network's raw outputs are the mean of a Gaussian (learned standard
deviation, from 0.5 for both the u logit and w / 0.2 rad/s), agents decide
every 0.5 s, and each gets +1 per gate it passes itself. The critic sees
privileged state (the next two gates in the agent's frame, its passes, its
neighbours, the swarm's centroid) and is only used in training. A
behaviour-cloning term on the rule's (u, w) for the same images (weight
0.1) anchors the policy, and an update stops once the KL to the rollout
policy passes 0.02. These are the remedies the gate network's RL (above)
pointed to. Here an agent's turn rate sets its heading directly, instead of
a bearing that attraction and alignment mostly override.

Thirty iterations of 20 training courses each (about 450,000 decisions;
100 min; log `models/rl_full_big.log`) stayed stable: every update ran its
full 196 steps at a KL of 0.001–0.004, and the cloning loss stayed at
0.47–0.55. On the 60 validation courses every checkpoint from iteration 9
on beat the start except iteration 12:

| checkpoint | through every gate (validation) | runs with all 25 | vs start |
|---|---|---|---|
| start (`motionnet_big_dagger2.pt`) | 91.1% | 11 / 60 | |
| iterations 3, 6 | 88.9%, 89.5% | 11, 11 / 60 | −2.1 ± 1.8, −1.5 ± 1.9 |
| iterations 9–24 | 90.3–93.5% | 14–21 / 60 | −0.8 to +2.4 |
| iteration 27 (best) | 93.9% | 17 / 60 | +2.8 ± 1.0 |
| iteration 30 (`motionnet_big_rl.pt`) | 92.3% | 14 / 60 | +1.2 ± 1.2 |

On the 60 held-out courses the gain is smaller and within about one
standard error:

| network | through each gate | agents through every gate | runs with all 25 | vs start | vs teacher |
|---|---|---|---|---|---|
| teacher | 99 / 97 / 96 / 96 / 95% | 93.4 ± 1.3% | 24 / 60 | | |
| start (`motionnet_big_dagger2.pt`) | 93 / 94 / 92 / 93 / 95% | 89.3 ± 2.2% | 14 / 60 | | −4.1 ± 1.9 |
| RL iteration 27 (picked) | 94 / 95 / 95 / 93 / 94% | 90.3 ± 2.2% | 13 / 60 | +0.9 ± 0.8 | −3.1 ± 2.0 |
| RL iteration 30 | 93 / 95 / 95 / 95 / 95% | 91.4 ± 1.3% | 15 / 60 | +2.1 ± 1.7 | −2.0 ± 1.3 |

So RL helps a little, consistently on the validation courses and
within noise on the held-out ones. It's the first RL run here that
doesn't lose to the network it started from. The updates stayed far below
the KL target, and the return on the training courses was still drifting
up at iteration 30 (64% through every gate over iterations 3–10, 71% over
23–30, with the courses drawn moving it by ±8 points). Longer runs or a
larger learning rate are the obvious next tries.

A **miss penalty** (`--miss-penalty 1`): −1 per gate missed as `rl.py`
defines it (crossed outside the posts, or skipped by passing a later gate),
and −1 at the end for each gate neither passed nor missed. With this, the end
is terminal instead of bootstrapped. A missed gate passed later still pays
+1, as the score counts it. Otherwise the run was the same as above (same
start, same training courses per iteration; log `models/rl_full_big_miss.log`,
106 min). On the training courses only about 2% of agent–gate pairs end
missed. Most of the penalty is the end charge for gates still open when the
run times out, which is close to the +1 those agents already don't get.
Over iterations 23–30, the share of gates passed rose from 83.4% (first run)
to 87.5%, but the share through every gate didn't (70.7% → 68.9%). On the
validation courses, iterations 9–30 gained +0.7 on average (−0.5 to +1.9),
against +1.6 without the penalty. The individual gates improved (96–98% at
gates 2–4), but the agents through every gate didn't. The pick (iteration
18, +1.9 ± 1.0 on validation) scored 89.8% on the held-out courses,
+0.5 ± 1.6 against the start. So the penalty doesn't help. The other remaining
difference from the teacher is the view: the 180° camera can't see the
neighbours behind an agent, which the teacher's spacing still counts.

A **team reward** (`--team-reward 1 --miss-penalty 0`): each agent's reward
for an interval also gets the swarm's mean reward for it, so an agent gains
when its neighbours get through. The critic also sees the whole swarm (the
share through each gate, the spread, the largest connected group). Execution
stays decentralised: each agent still acts on its own image. Otherwise the
run was the same as the first (log `models/rl_full_big_team.log`, 105 min).
The critic fit better (value loss about 0.0006 against 0.001), but on the
training courses the run tracked the first one (69.3% against 68.9% through
every gate over iterations 14–26). On the validation courses, iterations 9–30
gained +0.1 on average (−1.9 to +1.6), against +1.6 for the first run. The
pick (iteration 27, +1.6 ± 0.9 on validation) scored 90.7% on the held-out
courses, +1.4 ± 1.5 against the start, level with the first run's picks.
Rewarding the swarm's progress doesn't help either. With one network shared
by every agent, each agent's own gate reward already pushes all of them the
same way.

**Moving gates, zero-shot** (`full evaluate --gate-motion AMPLITUDE PERIOD
[--gate-swing DEG]`; `emergent_leaders.GateMotion`). Each gate moves
sinusoidally about its place on the course: it slides along its post line
and/or turns about its centre. The phase is random per gate and course, the
same for every controller. Sensing, the camera and post avoidance see the
gates where they are, and a pass is judged in the gate's own frame. The
networks are used as trained, on static gates only. "Base model" is the same
rule with global alignment (`rule-global`). On the 60 held-out courses, with
a period of 120 s (agents drive at up to 0.1 m/s), the share of agents
through every gate, with the paired change from static gates in brackets:

| controller | static | slide ±1 m (peak 0.05 m/s) | slide ±2 m (0.10 m/s) | swing ±30° |
|---|---|---|---|---|
| base model (global alignment) | 97.1% | 71.7% (−25.4 ± 3.7) | 34.4% (−62.7 ± 2.0) | 90.3% (−6.7 ± 1.3) |
| teacher (local alignment) | 93.4% | 69.0% (−24.4 ± 2.9) | 27.3% (−66.1 ± 2.0) | 89.9% (−3.5 ± 2.0) |
| `motionnet_big_dagger2.pt` | 89.3% | 45.1% (−44.3 ± 4.5) | 4.5% (−84.9 ± 2.2) | 61.6% (−27.7 ± 4.0) |
| `motionnet_big_rl.pt` | 91.4% | 49.9% (−41.5 ± 4.4) | 5.8% (−85.6 ± 1.7) | 71.2% (−20.2 ± 3.3) |

The rules hardly notice swinging gates, but sliding ones cost them a quarter
of the agents at ±1 m and two thirds at ±2 m. The networks lose about twice
as much everywhere: the gap to the teacher grows from 2–4 points to 19–28.
RL beats imitation clearly only on swinging gates (+9.6 ± 3.4; slides +4.9 ±
5.3 and +1.3 ± 1.2). The failures differ in kind. On 10 of the courses,
52–65% of the networks' failing agents missed a gate (crossed outside the
posts or skipped it), against 15–28% of the teacher's. Every sliding-gate run
of the teacher hit the 600 s limit. With 1200 s the teacher reaches 73%
instead of 71% at ±1 m, and 61% instead of 28% at ±2 m. The RL network stays
at 55% at ±1 m. So at ±2 m the rule is mostly slowed down, while the networks
miss gates that move: a gap moving across the image is something they have
never seen. The rule's remaining failures at ±1 m are agents still behind an
open gate at the end, with company (not cut off from the swarm), not misses.

**What the camera needs to show** (`full train --fov DEG`, `--agents
ring|plain|face`). The small network was trained again from scratch, four
times, with the same protocol and training courses as `motionnet.pt`
(cloning on 20 runs, 5 DAgger rounds of 30, 4 epochs), each time with one
change to the camera:

- `--fov 90` and `--fov 45` narrow the camera at the same 2.5° per column,
  so the image is an exact crop of the 180° one: 36 and 18 columns wide.
- `--agents plain` drops the colour ring, so agents are plain grey and do
  not show which way they face.
- `--agents face` makes them grey with a dark "face" over the front 120° of
  the body. A camera sees the face across the middle of an agent that faces
  it, as a sliver on the side of one seen side-on, and not at all from
  behind.

For each version, rounds 3–5 were scored on the validation courses, and the
best was then scored on the held-out courses. The baseline (180°, ring) was
picked the same way.

| camera | validation, rounds 3 / 4 / 5 | held-out (picked) | vs baseline |
|---|---|---|---|
| 180°, colour ring (baseline) | 46.6 / 83.3 / 78.9% | 82.9% (round 4) | |
| 180°, plain agents | 50.8 / 57.9 / 77.2% | 73.9% (round 5) | −9.1 ± 2.4 |
| 180°, face | 48.7 / 82.1 / 80.7% | 81.3% (round 4) | −1.6 ± 2.7 |
| 90°, colour ring | 1.1 / 5.6 / 4.3% | 3.1% (round 4) | −79.8 ± 2.3 |
| 45°, colour ring | 2.7 / 0.5 / 0.5% | 1.8% (round 3) | −81.1 ± 2.4 |

(The held-out differences are paired per course. The teacher scores 95.3%
on the validation courses and 93.4% on the held-out ones.)

Both narrow cameras fail outright: fewer than two thirds of the agents get
through even the first gate. Their training never takes off. The held-out
image loss rises from round to round (90°: 2.8 to 5.6; 45°: 3.2 to 7.1;
180°: about 0.8 throughout). The turn-rate correlation sinks to about 0.3
(180°: about 0.72). Much of what the teacher reacts to lies outside a narrow
view: neighbours beside the agent, and posts once the gate is close. Once
the network has driven an agent somewhere the teacher would not go, the
teacher's label is often a hard turn towards something the image does not
show. Each DAgger round adds more such images.

Without any cue to heading, the network loses 9 points on the held-out
courses. Plain agents were also the slowest to train (57.9% at round 4).
The face recovers almost all of it: 7.5 ± 2.9 points better than plain
agents, and level with the colour ring. The small network's score swings by
more than 30 points from round to round, though, so one run per camera settles
only the large effects: the narrow cameras, and plain agents against the
other two.

**Narrow cameras with a camera-only teacher, and PPO** (`full train
--teacher camera`, `full_rl --teacher camera`; `full evaluate rule-fovDEG`
scores the teacher itself). The camera teacher is the same rule, but it
senses only what lies in the camera's field of view, within its usual
ranges (occlusion is ignored):

- neighbours, for spacing, attraction and alignment;
- gate posts, for gate leadership, sticky targets included;
- posts, for post avoidance.

As a controller it is poor. On the held-out courses it gets 0.2% of the
agents through every gate at 180°, 15.8% at 90° and 3.4% at 45° (the full
teacher: 93.4%). The rule's spacing assumes it sees all around. At 180°
only the neighbours ahead push an agent back, and nothing behind pushes it
on, so the queue at the first gate stalls. At 90° and 45°, nothing keeps
agents apart sideways: they close up until they touch (median gap 0.2 m) and
squeeze through as a pack.

Imitating the camera teacher works where imitating the full teacher did
not. With the same DAgger protocol, the 90° network's held-out image loss
stays at 0.36–0.44 (full teacher: rising from 2.8 to 5.6). Its turn-rate
correlation is 0.85–0.92 (full teacher: 0.33–0.46). In closed loop it
matches its teacher: 13.9% against 15.8% (−1.9 ± 3.8). The 45° network fits
its labels too (loss 0.15), but drives worse than its weak teacher (0.1%
against 3.4%; 14% against 33% of the gates passed).

PPO then started from each picked narrow network. The settings were those of
the first run, except the learning rate (1e-4 instead of 3e-5) and the
number of iterations (40). The cloning anchor used the network's own
teacher. The best of iterations 10/20/30/40 on the validation courses was
then scored on the held-out courses, paired against the starting network:

| start | every gate: start → PPO | gates passed: start → PPO |
|---|---|---|
| 90°, full teacher (`fov90_dagger4`) | 3.1 → 12.0% (+8.9 ± 2.4) | 32.9 → 57.8% (+24.9 ± 2.4) |
| 90°, camera teacher (`cam90`) | 13.9 → 24.9% (+11.0 ± 3.9) | 44.6 → 51.9% (+7.4 ± 2.4) |
| 45°, full teacher (`fov45_dagger3`) | 1.8 → 2.1% (+0.3 ± 0.9) | 32.4 → 40.9% (+8.5 ± 1.4) |
| 45°, camera teacher (`cam45_dagger3`) | 0.1 → 0.9% (+0.8 ± 0.4) | 14.2 → 29.9% (+15.7 ± 1.1) |

PPO helps much more here than on the 180° network: every gain in gates
passed is large and clear. The 90° camera-teacher network ends 9.1 ± 4.0
points above its own teacher, at 24.9%, the best narrow controller. Neither
45° network comes close to getting a swarm through all five gates.
Whichever teacher it learns from, and with RL, a 90° camera stays far below
180° (82.9% for the small network).

## Usage

```sh
pip install -e ../emergent_leaders -e ".[dev]"

python -m vision_leaders.train --out models/goalnet.pt               # ~40 min on 22 cores
python -m vision_leaders.evaluate models/goalnet.pt                  # network vs rule
python -m vision_leaders.run --model models/goalnet.pt --gates 3 --seed 0 --video slalom.mp4
python -m vision_leaders.run --gates 3 --seed 0 --teacher camera     # camera-limited rule drives
pip install -e ".[evolve]"
python -m vision_leaders.evolve --out models/aim_evolved.json --courses 12   # ~90 min on 22 cores
python -m vision_leaders.evolve --out models/aim_evolved_fixed.json --popsize 10 --courses 16 \
    --fix goal_gain=4 --fix beta=0.5 --init models/aim_evolved_default_motion.json
python -m vision_leaders.train --out models/goalnet_aim.pt --aim models/aim_evolved_default_motion.json
python -m vision_leaders.train --out models/goalnet_centre90_r6.pt --lone-post-aim centre --sense-range 6 \
    --max-turn 90 --duration 450
python -m vision_leaders.evaluate models/goalnet_centre90_r6.pt --rules centre --sense-range 6
python -m vision_leaders.run --model models/goalnet_centre90_r6.pt --lone-post-aim centre --sense-range 6 \
    --course winding --gates 5 --gate-spacing 7 --seed 10 --duration 600 --video winding10.mp4
G="--sense-range 6 --sticky-targets --loose-radius 3.5 --post-avoid 0.3"
python -m vision_leaders.train --out models/goalnet_r6_gateopts.pt --lone-post-aim centre --max-turn 90 \
    --duration 450 $G
python -m vision_leaders.evaluate models/goalnet_r6_gateopts.pt --rules centre $G
python -m vision_leaders.run --model models/goalnet_r6_gateopts.pt --lone-post-aim centre $G \
    --course winding --gates 5 --gate-spacing 7 --seed 9 --duration 430 --camera-agent 14 \
    --video models/goalnet_r6_gateopts_winding9.mp4   # 25 / 25 through every gate
python -m vision_leaders.train --out models/goalnet_r6_varied_large.pt --lone-post-aim centre --max-turn 90 \
    --duration 600 --varied-courses --bc-runs 60 --dagger-runs 30 --channels 32 64 64 --hidden 256 \
    --save-data data/varied_r6 $G                                     # ~4 h; the data takes 5 GB
python -m vision_leaders.train --out models/other_size.pt --lone-post-aim centre --channels 16 32 32 \
    --hidden 128 --data data/varied_r6 --dagger-iters 0 $G            # another size on the same data
python -m vision_leaders.rl --init models/goalnet_r6_gateopts.pt --out models/goalnet_r6_rl.pt \
    --lone-post-aim centre $G                                         # PPO fine-tuning, ~75 min; --lr 3e-5 is stabler
python -m vision_leaders.rl --init models/goalnet_r6_gateopts.pt --out models/goalnet_r6_rl_free.pt --lr 3e-5 \
    --iterations 24 --free-leaders --progress-weight 1 --centre-weight 0.5 --time-penalty 0.002 \
    --lone-post-aim centre $G                                         # finer rewards, free gate leaders
python -m vision_leaders.evaluate models/goalnet_r6_rl.pt --rules centre --decide-every 10 $G
python -m vision_leaders.train --init models/goalnet_r6_gateopts.pt --out models/goalnet_r6_d10.pt --winding-only \
    --max-turn 90 --duration 450 --bc-runs 20 --dagger-iters 5 --dagger-runs 30 --decide-every 10 \
    --lone-post-aim centre --save-data data/dagger10 $G               # more DAgger, deciding as it drives
python -m vision_leaders.train --init models/goalnet_r6_d10.pt --out models/goalnet_r6_turn90.pt --winding-only \
    --max-turn 90 --duration 450 --bc-runs 20 --dagger-iters 5 --dagger-runs 30 --decide-every 10 \
    --lone-post-aim centre --sticky-half-angle 90 --save-data data/turn90 $G   # out-of-view targets: turn
python -m vision_leaders.tune controller --model models/goalnet_r6_turn90.pt --out models/tuned_turn90.json \
    --sticky-half-angle 90 $G                                         # whole-swarm settings, CMA-ES
python -m vision_leaders.tune weights --model models/goalnet_r6_turn90.pt --out models/goalnet_r6_turn90_tuned.pt \
    --sticky-half-angle 90 $G                                         # the last layer instead
# the commands above were run at goal gain 4 (add --goal-gain 4 to reproduce them); from here on, 6
python -m vision_leaders.train --init models/goalnet_r6_turn90.pt --out models/goalnet_r6_gain6.pt --winding-only \
    --max-turn 90 --duration 450 --bc-runs 20 --dagger-iters 5 --dagger-runs 30 --decide-every 10 \
    --lone-post-aim centre --sticky-half-angle 90 --save-data data/gain6 $G   # teacher at goal gain 6
python -m vision_leaders.tune controller --fix goal_gain --model models/goalnet_r6_gain6.pt \
    --out models/tuned_gain6.json --sticky-half-angle 90 $G          # goal gain held at 6
# the full behaviour from the camera (full.py, full_rl.py)
G="--sense-range 6 --sticky-targets --sticky-half-angle 90 --loose-radius 3.5 --post-avoid 0.3"
python -m vision_leaders.full train --out models/motionnet.pt --epochs 4 --save-data data/full $G   # ~2.3 h
python -m vision_leaders.full train --out models/motionnet_more.pt --init models/motionnet.pt --data data/full \
    --save-data data/full --every 40 --epochs 4 $G                    # 5 more rounds, ~3.4 h
python -m vision_leaders.full train --out models/motionnet_big.pt --data data/full --save-data data/full \
    --channels 32 64 128 --hidden 256 --first-epochs 6 --epochs 2 --every 40 $G   # larger, ~9.6 h
python -m vision_leaders.full evaluate rule models/motionnet_big_dagger*.pt --seeds 200 60 $G   # pick a stage
python -m vision_leaders.full evaluate rule models/motionnet_big_dagger2.pt $G   # held-out courses
python -m vision_leaders.full_rl --init models/motionnet_big_dagger2.pt --out models/motionnet_big_rl.pt \
    --iterations 30 --save-every 3 --update-samples 100000 --miss-penalty 0 $G   # PPO fine-tuning
python -m vision_leaders.full_rl --init models/motionnet_big_dagger2.pt --out models/motionnet_big_rlteam.pt \
    --iterations 30 --save-every 3 --update-samples 100000 --miss-penalty 0 --team-reward 1 $G   # team reward
python -m vision_leaders.full evaluate rule rule-global models/motionnet_big_rl.pt --gate-motion 2 120 \
    --save models/eval_moving_slide2.json $G                          # moving gates, zero-shot
python -m vision_leaders.full train --out models/motionnet_face.pt --agents face --epochs 4 \
    --save-data data/full_face $G                                     # other cameras: --fov 90, --agents plain
python -m vision_leaders.full train --out models/motionnet_cam90.pt --fov 90 --teacher camera --epochs 4 \
    --save-data data/full_cam90 $G                                    # the camera-only teacher
python -m vision_leaders.full_rl --init models/motionnet_cam90.pt --out models/motionnet_cam90_rl.pt \
    --teacher camera --iterations 40 --save-every 5 --update-samples 100000 --miss-penalty 0 --lr 1e-4 $G
python -m vision_leaders.full evaluate rule-fov90 models/motionnet_cam90_rl_it30.pt $G
```

`run.py` builds courses and starts like `emergent_leaders.run` (same seed,
same course). Its videos show the swarm and, below it, the camera of one
agent (`--camera-agent`, ringed in the arena) with the rule's bearing
(dashed) and the network's (solid).
