# emergent-leaders

Flocking with emergent, goal-directed leaders. This is the model behind the
`random_walk/simulation.py` code in the `mas_random_walk` repository,
reimplemented as small, tested modules, plus gates that the swarm passes
through. All default parameters of the reference model match that code (see
`params.py`).

![Example run through a three-gate slalom](videos/gates_example_summary.png)

## Model

N unicycle agents, each with position $\mathbf{x}_i$ and heading $\theta_i$.
Agent $i$ senses the neighbours $\mathcal{N}_i$ within `sense_range`, at distance
$d_{ij}$ and body-frame bearing $\phi_{ij}$.

### Motion (`motion.py`)

A virtual force, expressed in agent $i$'s body frame:

$$\mathbf{f}_i = \alpha\,\mathbf{p}_i + \beta\,\mathbf{h}_i + G\,\gamma_i\,\mathbf{g}_i$$

- **Proximal control:**
  $\mathbf{p}_i = \sum_{j\in\mathcal{N}_i} F(d_{ij})\,[\cos\phi_{ij}, \sin\phi_{ij}]$ with
  $F(d) = -\varepsilon\,(2\sigma_i^4/d^5 - \sigma_i^2/d^3)$. The equilibrium spacing is
  $d_\text{des} = \sqrt2\,\sigma_i$: neighbours attract beyond it and repel inside it.
  Leaders use a smaller $\sigma$ (0.6 instead of 0.7).
- **Heading alignment:** $\mathbf{h}_i$ is the unnormalised sum of all agents'
  heading unit vectors, rotated into $i$'s frame, as in the reference.
  `local_alignment=True` (`--local-alignment` on the command line) sums only over
  $i$ and its neighbours in $\mathcal{N}_i$.
- **Goal direction:** $\mathbf{g}_i = [\cos(\psi_i-\theta_i), \sin(\psi_i-\theta_i)]$, where
  $\psi_i$ is the leader's goal heading. $\gamma_i = 1$ for leaders and 0 for followers.

The force maps to speed commands, which are integrated with forward Euler:

$$u_i = \operatorname{clip}(k_1 f_x + u_c,\ 0,\ u_\max),\qquad
\omega_i = \operatorname{clip}(k_2 f_y,\ -\omega_\max,\ \omega_\max)$$

### Leadership emergence (`leadership.py`)

Each agent computes a local **stability** from how evenly its neighbours are
spaced and how well they are aligned:

$$s_i = w_d\Big(1 - \tfrac{1}{|\mathcal{N}_i|}\textstyle\sum_j \tfrac{(d_{ij}-d_\text{des})^2}{d_\text{des}^2}\Big)
      + w_h\,\frac{\big|\sum_{j\in\mathcal{N}_i\cup\{i\}} e^{\mathrm{i}\theta_j}\big|}{|\mathcal{N}_i|+1}$$

At every step, a follower is promoted to leader with probability

$$P(s) = \frac{p_\max}{1 + e^{-k(s - s_0)}},\qquad s_0 = b - \ln(1/p_\max)/k.$$

Promotion can be restricted with `leader_type`: `inner` agents have a
neighbour in each of their four body-frame quadrants, and `outer` agents do
not. `free` allows any agent.

A new leader gets a **leg** from the goal model: a goal heading $\psi_i$ and a
path length. When it has travelled that length, it gets the next leg. After
`legs_per_tenure` legs it is demoted back to follower.

### Goal directions (`goals.py`)

A `GoalModel` assigns `(leg_lengths, goal_headings)` whenever an agent is
promoted or finishes a leg.

- `RandomWalkGoal(walk)`: the reference's random walks. Leg lengths come from a
  discretised Lévy-stable pdf, clipped to [4, 12] m. Headings are global and
  drawn from a wrapped Cauchy distribution centred on 0.

  | walk | stability α | ρ |
  |---|---|---|
  | `brown` | 2 | 0 |
  | `levy` | 1 | 0 |
  | `correlated` | 2 | 0.7 |

- `FixedGoal(heading)`: every leg points the same way.

Pass `explore=False` (`--no-explore`) to switch off these stability-driven
random-walk leaders, so that only gates create leaders.

### Gates (`gates.py`)

A gate is two posts `width` apart, centred on $\mathbf{c}$, with a passing
direction. The posts are solid discs of radius `post_radius` (0.15 m): an
agent that would end a step inside one is pushed back onto its edge. Agents do
not sense posts as obstacles (unless post avoidance is on, below), so they
bump into them and slide off.

- **Sensing:** an agent senses a post perfectly when it is within
  `gate_sense_range` (4 m). Its **target** depends on how many posts of the
  gate it senses:
  - both posts: the gate centre, if the centre is in front of it, i.e. within
    `gate_front_half_angle` (90°) of its heading;
  - one post: that post, if it is in front. Closing in on it brings the other
    post into range, and the target moves to the centre.

  With both posts sensed and the centre behind, the agent is through (or
  beside) the gate and has no target. With `gate_front_posts`
  (`--front-posts`, off by default) a gate also counts as in front while a
  sensed post of it is and the agent hasn't crossed its line, so an agent
  beside the gate, whose centre is already behind it, keeps aiming for it
  instead of going round a post. An agent with targets at two gates aims
  for the nearer one: the gate it is about to pass, and, once that gate's
  centre is behind it, the next one.
- **Gate leaders:** any agent with a gate target becomes a leader, whatever its
  stability. Its goal heading $\psi_i$ points at the target and is updated
  every step. It is demoted as soon as it has no target in front of it,
  typically right after passing through. That way it never turns back. A gate
  target overrides a random-walk leader's current leg.
- **Pausing exploration (optional, off by default):** with
  `pause_exploration_at_gates=True` (`--pause-exploration HOLD_OFF`), random-walk
  leaders step down and none are promoted while any agent has a gate target,
  and for `exploration_hold_off` seconds after the last one is lost.
- **Passages:** an agent passes a gate when it crosses the line between the
  posts in the passing direction. `Simulation.gate_pass_time` records the time
  of each agent's first passage through each gate.
- **Getting all agents through (optional, off by default):** three changes
  that together cut the misses by about three quarters (see "Getting all of
  the swarm through" below):
  - `gate_sticky` (`--sticky-targets`): an agent keeps its gate target until
    it crosses that gate's line, as long as it senses a post of it. Neither
    the in-front check nor a nearer target at the next gate takes it away.
    With `gate_sticky_yield` (`--sticky-yield`) it gives way to a nearer
    gate the agent targets afresh and whose line it hasn't crossed, e.g. the
    gate a straggler is still short of after locking onto the next one.
    With `gate_sticky_half_angle` (`--sticky-half-angle`, degrees on the
    command line; off by default) a kept target further than that from the
    heading is aimed at along the edge of that angle, on its side, so the
    agent turns towards where the gate left its view instead of aiming
    behind itself (for camera-based agents, which can't see behind them);
  - `gate_loose_radius` (`--loose-radius`): an agent with a gate target
    within this distance of the gate's centre stops aligning (its attraction
    to its neighbours stays);
  - `post_avoid_sigma`, `post_avoid_weight` (`--post-avoid`,
    `--post-avoid-weight`): posts repel agents with the repulsive half of the
    proximal force, $F(d)$ for $d < \sqrt{2}\,s$ with $s$ = `post_avoid_sigma`
    and $d$ the distance from the post's edge, weighted
    `post_avoid_weight` · α (default 3).

**Course rules.** Courses are assumed to keep the next gate in view: while the
swarm passes a gate, some agent already senses the next one. `Simulation`
refuses a course unless:

- a post of each next gate lies within `gate_sense_range` of the point
  `gate_lookahead` (3.5 m) straight past the current gate's centre. That's how
  far the swarm's front reaches past a gate before its last agent crosses:
  3.5–4.3 m for 25 agents;
- `gate_sense_range` exceeds half the gate width, so that both posts can be
  sensed at all;
- posts of non-consecutive gates are more than twice `gate_sense_range` apart,
  so that no agent senses a gate out of order.

Pass `check_course=False` (`--no-course-check`) to run a course that breaks
these rules.

`Simulation.perceive_gates()` returns what each agent aims for; subclasses
override it to replace the perfect sensing (as
[`vision_leaders`](../vision_leaders/) does with cameras).
`gate_targets(..., visible=mask)` applies the rule to only the posts a mask
marks as visible; with `gate_sticky` it also takes each agent's previous
target and the gates it has passed (`previous=`, `passed=`).
`Simulation.near_gate()` returns the agents that stop aligning under
`gate_loose_radius`; subclasses override it when the gate target is not
known exactly.
`Simulation.goal_terms()` returns each agent's goal weight γ and goal
heading for the force; subclasses override it to weight the goal term
continuously (`virtual_force(..., goal_weight=...)`).
`Simulation.spacing()` returns each agent's σ; subclasses override it to
change the desired distances (`virtual_force(..., sigma=...)`).
`Simulation.alignment(geometry)` returns the (n, n) mask of whom each agent
aligns its heading with, or None for the default (the whole swarm);
subclasses override it to change the alignment partners
(`virtual_force(..., align_with=...)`).
`Simulation.attraction()` returns a factor on the attraction to neighbours
(0 keeps only the repulsion), per agent or per pair, or None for full attraction
(`virtual_force(..., attraction=...)`).
`Simulation.speed_limit()` returns a per-agent cap on the forward speed, or
None for no cap. `Simulation.extra_force()` returns a per-agent body-frame
force (f_x, f_y) added to the virtual force, or None for none.

`Simulation.next_gate_in_view()` reports, for each gate, whether some agent
did aim at the next gate before the last agent was through.

`slalom_course(n_gates, spacing, offset, width)` builds a course along +x with
alternating lateral offsets; each gate faces away from the previous one. Its
default 7 m spacing is the largest the default 4 m range allows.
`max_slalom_spacing(gate_sense_range, gate_lookahead, n_gates)` finds the
largest spacing for other ranges, and `run.py` uses it unless
`--gate-spacing` is given:

| gate range | 3 m | 4 m | 5 m | 6 m | 8 m |
|---|---|---|---|---|---|
| largest spacing, 1 m offsets | 6 m | 7 m | 8 m | 9 m | 11 m |
| largest offset (0.5 m steps) | 1 m | 1.5 m | 2 m | 2.5 m | 3.5 m |

`winding_course(turns, spacing, start, width)` places each gate `spacing`
from the previous one, turned by the next angle in `turns`, and faces it
along the new direction. `random_turns(n_gates, max_turn, rng)` draws the
turns uniformly and redraws until the course doesn't fold back on itself.
With `--course winding`, `run.py` draws turns up to `--max-turn` (default
90°) from `--seed`. `max_spacing(build, gate_sense_range, gate_lookahead)`
finds the largest spacing for any course builder. At the default 4 m range, a
single turn allows:

| turn | 0° | 15–30° | 45° | 60° | 75° | 90° |
|---|---|---|---|---|---|---|
| largest spacing | 6.5 m | 7 m | 6 m | 5.5 m | 4.5 m | 3.5 m |

Most random courses with turns up to 90° have no spacing that keeps the next
gate in view, so `run.py` asks for `--gate-spacing` and `--no-course-check`.

## Usage

```sh
pip install -e ".[dev]"

python -m emergent_leaders.run --walk levy --duration 500 --live          # interactive window
python -m emergent_leaders.run --walk correlated --seed 0 \
    --video run.mp4 --summary run.png                                    # MP4 replay + summary figure
python -m emergent_leaders.run --goal-heading 45 --summary goal45.png    # fixed goal direction
python -m emergent_leaders.run --local-alignment --live                  # align with neighbours only
python -m emergent_leaders.run --gates 5 --course winding --gate-spacing 7 --no-course-check \
    --start-heading 0 --sigma-leader 0.7 --seed 1 --live                 # random winding course
```

The gate examples, `videos/gates_example.mp4` (default 4 m range, gates 7 m
apart) and `videos/gates_range8.mp4` (`--gate-range 8 --duration 400`, gates
11 m apart):

```sh
python -m emergent_leaders.run --gates 3 --start-heading 0 --no-explore --sigma-leader 0.7 \
    --seed 0 --duration 320 --video videos/gates_example.mp4 --summary videos/gates_example_summary.png
```

`videos/gates_winding.mp4` is a five-gate winding course, gates 7 m apart,
with turns of 55°, 55°, 3° and −39°. 23 / 17 / 24 / 25 / 20 agents get
through, and the next gate was in view at every passage. The 55° turns break
the course rules at this spacing (the largest is about 6 m for 45°). Seeds
whose course has a turn of 75° or more usually lose the swarm at that turn.

```sh
python -m emergent_leaders.run --gates 5 --course winding --gate-spacing 7 --no-course-check \
    --start-heading 0 --no-explore --sigma-leader 0.7 --seed 5 --duration 440 \
    --video videos/gates_winding.mp4 --summary videos/gates_winding_summary.png
```

With all three changes for getting all agents through, at a 6 m gate range
and aiming at the centre (all 25 agents get through each gate of this run):

```sh
python -m emergent_leaders.run --gates 3 --start-heading 0 --no-explore --sigma-leader 0.7 \
    --gate-range 6 --gate-spacing 7 --no-course-check --lone-post-aim centre \
    --sticky-targets --loose-radius 3.5 --post-avoid 0.3 --seed 0 --duration 320
```

From Python:

```python
import numpy as np
from emergent_leaders import ModelParams, Simulation, grid_swarm, slalom_course
from emergent_leaders.visualize import plot_summary, render_video

params = ModelParams(sigma_leader=0.7)
start = grid_swarm(25, np.random.default_rng(0), heading=0.0)
sim = Simulation(params=params, state=start, gates=slalom_course(3), explore=False, seed=0)
history = sim.run(n_steps=6_400, record_every=10)
plot_summary(history, sim.params, "summary.png")
render_video(history, "run.mp4")
```

## Gate passing: first results

All results are for 25 agents on a three-gate slalom with 4 m wide gates and
1 m offsets, as far apart as the range allows, with solid posts and 10 seeds.
Unless stated otherwise, the swarm starts facing the course (0° ± 30°), with
`sigma_leader` = 0.7 and no explorers (`--no-explore`).

| gate range | spacing | `sigma_leader` | through gate 1 | gate 2 | gate 3 | runs with > 50% through all three | next gate in view |
|---|---|---|---|---|---|---|---|
| 8 m | 11 m | 0.7 | 99% | 99% | 93% | 10 / 10 | 20 / 20 |
| 8 m | 11 m | 0.6 (reference) | 97% | 38% | 17% | 2 / 10 | 14 / 14 |
| 6 m | 9 m | 0.7 | 100% | 98% | 88% | 10 / 10 | 20 / 20 |
| 5 m | 8 m | 0.7 | 98% | 95% | 79% | 9 / 10 | 19 / 20 |
| **4 m (default)** | **7 m** | **0.7** | **92%** | **90%** | **82%** | **10 / 10** | **20 / 20** |
| 4 m | 7 m | 0.6 (reference) | 73% | 24% | 8% | 1 / 10 | 11 / 11 |
| 3 m | 6 m | 0.7 | 82% | 86% | 71% | 10 / 10 | 20 / 20 |
| 3 m | 6 m | 0.6 (reference) | 56% | 54% | 8% | 0 / 10 | 16 / 16 |

"Next gate in view" counts the passages of gates 1 and 2 (when anyone passed)
in which some agent aimed at the next gate before the last agent was through.

On the default course (4 m range, 7 m spacing):

| start | explorers | through gate 1 | gate 2 | gate 3 | runs with > 50% through all three |
|---|---|---|---|---|---|
| facing the course | off | 92% | 90% | 82% | 10 / 10 |
| facing the course | on | 91% | 89% | 85% | 9 / 10 |
| random headings | off | 71% | 72% | 66% | 8 / 10 |
| random headings | on | 70% | 74% | 73% | 8 / 10 |

Findings:

- **Next gate in view:** it held in 138 of 140 passages across the first
  table; the two misses were near misses at 5 m. This rule is what makes short
  ranges work. Earlier, gates were 17 m apart and no agent sensed anything for
  about 9 m after a gate. The swarm drifted between gates, by 5–40° in heading
  at 4 m, and 3–6 m ranges got only 0–7 of 10 runs through. A first version of
  the check measured from anywhere within 3.5 m past the opening. It missed
  1 in 4 passages at 4–5 m, because the swarm's front is near the middle, not
  the corner closest to the next gate.
- **Single posts:** aiming at a lone post brings the swarm to the first gate
  even at short range. Before that rule, a 5 m range missed the first gate in
  about 2 of 3 runs. At 3–4 m, 8–18% of agents still pass beside gate 1.
- **Leader spacing:** gate leaders appear together on the side of the swarm
  facing the gate. With the reference's tighter leader spacing ($\sigma$ = 0.6)
  they pull together, and that lopsided squeeze turns the swarm. When they are
  all demoted after a gate, the formation relaxes and swings by 10–50°, so the
  swarm usually misses the next gate. This was diagnosed on the earlier
  17 m course. On the current courses, 0.6 gets most of the swarm through
  all three gates in at most 4 of 10 runs at any range from 3 to 8 m.
- **Most of the swarm leads:** even at 4 m, nearly every agent (up to 25)
  becomes a gate leader at each gate's peak, and about 13 on average while any
  agent has a gate target.
- **Explorers:** on this course, stability-driven random-walk leaders make no
  measurable difference, with or without a facing start. They raise the mean
  number of leaders from about 4–6 to about 10.
- **Gates further apart:** these courses break the course rules on purpose,
  with 2000 s per run. Random-walk leaders don't find gates the swarm has lost;
  they mostly lower its chance on the first approach:

  | spacing | no explorers | Lévy | Lévy, paused + 120 s | Brownian | Brownian, paused + 120 s |
  |---|---|---|---|---|---|
  | 7 m | 10 / 10 | 9 / 10 | 10 / 10 | 9 / 10 | 10 / 10 |
  | 12 m | 2 / 10 | 4 / 10 | 2 / 10 | 3 / 10 | 2 / 10 |
  | 17 m | 1 / 10 | 0 / 10 | 1 / 10 | 0 / 10 | 1 / 10 |
  | 25 m | 1 / 10 | 0 / 10 | 0 / 10 | 0 / 10 | 1 / 10 |

  The table counts runs that get most of the swarm through all three gates.
  Without explorers the swarm keeps going nearly straight, which on this
  slalom passes close to the next gate. Unpaused explorers pull it off that
  line, and their random walk (4–12 m legs in uniformly random directions)
  rarely brings it back within range. Pausing restores the straight-line
  chance but adds nothing beyond it. With no hold-off, exploration resumes
  before the swarm reaches the next gate and hurts at 12 m (1 of 10 runs);
  hold-offs of 120 s and 240 s give about the same results as no explorers.
- **Winding courses:** 10 random five-gate courses with turns up to 90°
  (`random_turns(5, 90°, default_rng(1000 + k), min_separation=1.5)`, so
  consecutive turns are below about 83°), 3000 s per run, course check off.
  "Gates reached" counts consecutive gates with most of the swarm through:

  | spacing | no explorers | Lévy | Lévy, paused + 120 s | Brownian | Brownian, paused + 120 s |
  |---|---|---|---|---|---|
  | 7 m | 2.5 (3 / 10) | 2.7 (2 / 10) | 2.5 (3 / 10) | 3.1 (3 / 10) | 2.5 (3 / 10) |
  | 12 m | 1.7 (0 / 10) | 1.5 (0 / 10) | 1.7 (0 / 10) | 1.8 (0 / 10) | 1.9 (0 / 10) |
  | 17 m | 1.4 (0 / 10) | 1.3 (0 / 10) | 1.4 (0 / 10) | 1.2 (0 / 10) | 1.7 (0 / 10) |

  Each cell is the mean number of gates reached, with the runs that reach all
  five in brackets. Turns decide the outcome. At 7 m without explorers, the
  swarm took every turn of 56° or less except a 45° one, and stopped at 5 of
  6 turns of 75° or more. A 90° turn keeps the next gate in view only up to
  3.5 m spacing. Unpaused Brownian explorers carried the swarm past a 56° and
  a 77° turn it had missed without them, but never past the 75–90° turns
  right after gate 1. In one run the swarm missed gate 2 but went through
  gates 3–5. With 10 runs, these differences are within noise. Paused
  explorers give the same result as none at 7 m.
- **Why agents miss gates** (rule, explorers off; 92 of 750 agent-passages
  missed on the default slalom, 200 of 1400 on the 7 m winding courses, at
  gates most of the swarm passed): every agent that missed a gate had aimed
  at it itself. The misses are edge agents (86% on the slalom were in the
  outer 40% of the swarm as it crossed). About a third were caught on a post
  (37% slalom, 32% winding); most others crossed the gate line just outside
  a post (on the slalom mostly on the side towards the next gate, or at the
  last gate); only 2–3% never reached the line. The swarm moves as one
  block: while aiming at a gate, agents' headings stay within 2.5–3.6° of the
  swarm's on average (median maximum 7–12°), although their targets are
  26–29° off their headings. Global alignment (up to β·25 ≈ 12.5) outweighs
  the goal pull (G = 4), which by itself would allow at most
  asin(4/12.5) ≈ 19°. The block is wider (4.15 m) than the clear opening
  between the posts (4 m − 2 × 0.15 m = 3.7 m), and its centre crosses a
  median 0.4 m off the gate centre, so its edges hit or miss the posts.
  But most of these misses come from aiming at a lone post (see *Lone-post
  aiming* below), not from the swarm's width.
- **Lone-post aiming causes most misses.** An agent that senses only one
  post of a gate aims at that post, so it steers onto it or just past it.
  Agents that missed spent 84–89% of their time aiming at the gate with only
  one post sensed; agents that passed spent 35–39%. With a privileged rule
  in which every agent that senses any post of a gate aims at its centre,
  and with wider gates (rule otherwise unchanged, explorers off; through
  each gate, runs with most of the swarm through all gates, and misses at
  gates most of the swarm passed):

  | width | rule, slalom | centre, slalom | rule, winding | centre, winding |
  |---|---|---|---|---|
  | 4 m | 92/90/81%, 10 / 10, 12.3% | 98/96/91%, 10 / 10, 4.7% | 93/57/40/31/25%, 5 / 20, 14.3% | 98/68/44/31/34%, 6 / 20, 8.3% |
  | 5 m | 90/84/82%, 10 / 10, 14.4% | 100/100/98%, 10 / 10, 0.7% | 90/54/40/29/25%, 5 / 20, 19.7% | 100/66/39/29/15%, 3 / 20, 1.1% |
  | 6 m | 81/44/48%, 4 / 10, 31.8% | 100%, 10 / 10, 0% | 83/45/47/21/20%, 1 / 20, 28.4% | 100/51/25/10/5%, 1 / 20, 0% |
  | 7 m | 57/20/19%, 1 / 10, 42.2% | 100%, 10 / 10, 0% | 62/27/24/10/2%, 0 / 20, 39.4% | 100/50/25/10/5%, 0 / 20, 0% |

  With the rule, wider gates are worse because more agents see only the post
  on their side, for longer. Aiming at the centre removes about 60% of the
  misses at 4 m (slalom; 40% winding); the rest is the swarm's width, and
  from 5 m on almost no agent misses. The winding courses still fail as a
  whole at the turns, and more so with wide gates.
- **Breaking formation near posts** doesn't help either. Agents within r of
  their nearest post stop aligning (k = 0) or align only with their k nearest
  neighbours; rule, explorers off, runs with most of the swarm through all
  gates, default slalom / five-gate winding at 7 m (baseline 10 / 10, 5 / 20):

  | r | k = 0 | k = 1 | k = 2 |
  |---|---|---|---|
  | 0.75 m | 9 / 10, 3 / 20 | 8 / 10, 3 / 20 | 9 / 10, 4 / 20 |
  | 1.5 m | 7 / 10, 3 / 20 | 7 / 10, 5 / 20 | 7 / 10, 4 / 20 |
  | 2.5 m | 9 / 10, 2 / 20 | 9 / 10, 2 / 20 | 9 / 10, 5 / 20 |

  Gate 1 moves by at most two points (92% → 89–94%). Without alignment the
  spacing forces hold the block together: for near-post agents with a gate
  target (r 1.5 m, k 0, slalom) the lateral spacing force (median 2.7) is
  about as strong as the goal pull (2.9) and opposes it 84% of the time, so
  headings still stay a median 5° off the swarm's although targets are 47°
  off. Near the desired distance the spacing force stiffens by
  α·ε/(2σ²) ≈ 30 per metre per neighbour, so a goal pull of 4 shifts an agent
  only about 0.1 m against its neighbours. Half of the near-post agents have
  no gate target (the post is already beside or behind them) and, without
  alignment, drift (median 7° off the swarm's heading).

  Dropping the attraction as well (repulsion kept) makes it worse. Same
  runs; near-post agents stop aligning and drop the attraction, either only
  those with a gate target or all of them:

  | r | with a gate target | all near-post agents |
  |---|---|---|
  | 0.75 m | 10 / 10, 4 / 20 | 8 / 10, 3 / 20 |
  | 1.5 m | 10 / 10, 3 / 20 | 5 / 10, 2 / 20 |
  | 2.5 m | 4 / 10, 1 / 20 | 3 / 10, 0 / 20 |

  Gate 1 falls from 92% to 78–88%; with r 2.5 m agents get separated from
  the swarm (on average 2–19 by the end). Dropping only the attraction
  (alignment kept, r 1.5 m, gate-target agents) gives 10 / 10, 4 / 20 but
  also 82% at gate 1. The swarm is crowded at a gate, and its spacing force
  pushes edge agents out, not in: for agents within 1.5 m of a post that
  aim at the gate (slalom), the component along the gate line points away
  from the gate centre 75% of the time (median 2.3 outward) at baseline and
  89% (2.8) with repulsion only. The goal pull (median 3.5 inward) is matched
  at baseline by alignment adding 2.5 inward, since the swarm as a whole is
  turning into the gate; breaking alignment removes that help.
- **Yielding near posts** (agents slow down to queue instead of pushing
  sideways) is worse still. Agents within r of a post that aim at the gate,
  with their goal more than θ off their heading, have their speed capped
  (u_max is 0.1 m/s); alignment and attraction stay. Same runs (baseline
  10 / 10, 5 / 20):

  | r, θ | cap 0.05 m/s | cap 0.02 m/s |
  |---|---|---|
  | 1.5 m, 15° | 6 / 10, 2 / 20 | 1 / 10, 0 / 20 |
  | 1.5 m, 30° | 4 / 10, 0 / 20 | 0 / 10, 0 / 20 |
  | 2.5 m, 15° | 7 / 10, 2 / 20 | 0 / 10, 0 / 20 |
  | 2.5 m, 30° | 7 / 10, 5 / 20 | 0 / 10, 0 / 20 |

  Gate 1 falls to 67–82%; at 0.02 m/s up to 20 agents end up separated from
  the swarm. On the slalom's gate 1 (r 1.5 m, 15°, 0.05 m/s) every agent
  that missed had yielded, and a quarter of the agents that yielded missed.
  A yielding agent falls back but keeps its lateral offset, and the swarm
  flows past it; 61% of the misses lost their gate target while still
  before the gate line (the gate centre moved to more than 90° off their
  heading), became followers, and were carried past the outside of the post
  (10% of misses at baseline). Yielding also starts too early: agents begin
  yielding a median 1.3 m from the gate centre, still inside the clear
  opening (1.85 m).
- **Tighter spacing at gates** doesn't get more of the swarm through. The rule
  drives (perfect sensing, explorers off), σ = 0.7 elsewhere; runs with most
  of the swarm through all gates, default slalom / five-gate winding at 7 m:

  | smaller σ for | σ 0.6 | σ 0.5 |
  |---|---|---|
  | nobody (baseline) | 10 / 10, 5 / 20 | |
  | agents with a gate target | 1 / 10, 0 / 20 | 0 / 10, 0 / 20 |
  | agents with any post in range | 2 / 10, 0 / 20 | 0 / 10, 0 / 20 |
  | everyone, while any agent has a gate target | 3 / 10, 2 / 20 | 5 / 10, 2 / 20 |
  | everyone, from first sighting until the first agent passes | 9 / 10, 2 / 20 | 4 / 10, 1 / 20 |
  | everyone, until half the swarm has passed | 7 / 10, 2 / 20 | 0 / 10, 0 / 20 |

  Giving some agents a smaller σ than their neighbours makes the interaction
  non-reciprocal: the squeezed agent is attracted to a neighbour that is
  repelled by it, and the pair drives itself sideways. At σ 0.5 almost no
  agent reaches gate 1. This is also why the reference's tighter leader
  spacing (`sigma_leader` = 0.6) fails at gates. Squeezing everyone at once
  narrows the swarm (3.1 m instead of 4.2 m wide at σ 0.5) and gets 98% through
  gate 1, but also shortens it (3.6 m instead of 4.4 m long), so its front
  falls short of the course's 3.5 m lookahead: the next gate was in view in
  15 of 20 passages instead of 20 of 20, and half the runs never reached
  gate 3. Releasing the squeeze during a passage makes the swarm swing as it
  expands, like the swing after gate leaders are demoted.
- **Getting all of the swarm through** (centre aim, `gate_sense_range` 6 m,
  explorers off, rule driving; at 6 m the next gate is in view at the
  winding courses' sharp turns, see vision_leaders). At baseline 6% of the
  agents miss some slalom gate and 26% some winding gate. Of the winding
  misses, 82–100% pass a later gate: about 40% switched to the next gate
  before the line (its centre was nearer), about 55% dropped their target
  just before the line (the centre more than 90° off their heading, carried
  sideways by the swarm), and about 30% touched a post. Three changes,
  together:

  - **sticky target:** an agent keeps its gate target until it crosses
    that gate's line, while it senses a post of it (no in-front check, no
    switch to a later gate);
  - **loose near gates:** an agent with a gate target within 3.5 m of the
    gate's centre stops aligning (attraction kept; dropping it too is worse);
  - **post avoidance:** posts repel agents with the repulsive half of the
    proximal force, F(d) for d < √2·s, d from the post's surface, s 0.3 m,
    weighted 3α (via `Simulation.extra_force()`).

  Through each gate, agents through every gate, runs with all 25 through all:

  | | slalom | winding |
  |---|---|---|
  | baseline | 100/99/95%, 94%, 2 / 10 | 93/89/92/87/96%, 74%, 0 / 20 |
  | sticky | 100/100/95%, 94%, 1 / 10 | 97/93/94/92/97%, 83%, 0 / 20 |
  | loose 3.5 m | 99/99/98%, 96%, 3 / 10 | 98/95/95/90/93%, 83%, 1 / 20 |
  | sticky + loose | 99/99/97%, 96%, 2 / 10 | 99/97/96/97/98%, 90%, 4 / 20 |
  | post avoidance | 96/95/92%, 86%, 0 / 10 | 92/87/87/84/81%, 63%, 0 / 20 |
  | loose + avoidance | 96/100/99%, 96%, 3 / 10 | 96/97/96/93/92%, 82%, 1 / 20 |
  | sticky + avoidance | 96/95/91%, 87%, 0 / 10 | 94/95/93/92/94%, 77%, 0 / 20 |
  | all three | 99/100/100%, 99%, 8 / 10 | 99/100/97/99/98%, 94%, 9 / 20 |

  These are now `ModelParams` options (`gate_sticky`, `gate_loose_radius`
  3.5, `post_avoid_sigma` 0.3, `post_avoid_weight` 3; see Gates above).
  Each change alone helps little or hurts (avoidance alone pushes the
  crowded swarm off the posts and out of the opening); together they remove
  about three quarters of the misses. With avoidance at s 0.5–0.7 m every
  agent gets through every slalom gate in 9–10 of 10 runs, but winding
  passage falls (92–98% through each gate on average). The remaining winding misses
  (1.3% of agent-passages) cross the line 0.6–0.9 m outside a post without
  touching it; a quarter never aimed at that gate.

  Choosing partners instead of dropping alignment does no better. With the
  sticky target and post avoidance, the agents within 3.5 m of their gate's
  centre align with (and optionally are attracted only to) their k nearest
  neighbours, the agents aiming at the same gate, or the neighbours in
  front (within 90° of their heading). Agents through every gate, runs with
  all 25 through all, slalom / winding:

  | near-gate partners | alignment only | alignment and attraction | attraction only (no alignment) |
  |---|---|---|---|
  | whole swarm | 87%, 0 / 10; 77%, 0 / 20 (baseline) | | 99%, 8 / 10; 94%, 9 / 20 |
  | 1 nearest | 99%, 8 / 10; 90%, 8 / 20 | 92%, 0 / 10; 77%, 0 / 20 | 94%, 2 / 10; 77%, 1 / 20 |
  | 2 nearest | 98%, 5 / 10; 90%, 3 / 20 | 93%, 0 / 10; 79%, 0 / 20 | 94%, 2 / 10; 81%, 0 / 20 |
  | 3 nearest | 98%, 6 / 10; 89%, 2 / 20 | 94%, 0 / 10; 77%, 0 / 20 | 96%, 2 / 10; 79%, 0 / 20 |
  | 5 nearest | 98%, 5 / 10; 87%, 3 / 20 | 95%, 2 / 10; 82%, 2 / 20 | 99%, 8 / 10; 89%, 4 / 20 |
  | 8 nearest | | 96%, 3 / 10; 87%, 1 / 20 | 99%, 8 / 10; 93%, 5 / 20 |
  | same gate | 97%, 5 / 10; 88%, 2 / 20 | 97%, 4 / 10; 76%, 1 / 20 | 99%, 7 / 10; 76%, 1 / 20 |
  | in front | 95%, 4 / 10; 90%, 2 / 20 | 90%, 1 / 10; 77%, 0 / 20 | 94%, 0 / 10; 83%, 0 / 20 |
  | same gate, in front | 96%, 5 / 10; 90%, 3 / 20 | 90%, 0 / 10; 64%, 0 / 20 | 94%, 1 / 10; 64%, 0 / 20 |
  | none | 99%, 8 / 10; 94%, 9 / 20 | | |

  ("Attraction only" with the whole swarm is no near-gate alignment with full
  attraction, the best variant above.) Cohesion isn't what dropping
  alignment costs: with no near-gate alignment, at most 0.2 agents on
  average are outside the main group (connected within the 2 m sensing
  range) at any time, against 0–0.1 with alignment, and the last gate's
  median passage comes 5% later (397 s instead of 379 s on the winding
  courses). Restricting attraction is worse the fewer partners are left:
  it separates agents (up to 5 on average with same-gate agents in front)
  and gets fewer through; 8 nearest neighbours, nearly everyone within the
  2 m sensing range, does as well as full attraction. Attraction to the
  whole neighbourhood is what holds the near-gate agents inside the
  opening.
- **Random start:** with random headings, 8 of 10 runs still get most of the
  swarm through, even without explorers, because gate 1 is only 4–8 m from the
  start. This setup doesn't test finding a gate that is far away or behind.
- **Solid posts:** on average 3–7 agents per run touch a post. They slide off
  within at most 12 s; none is trapped.
- **Sharp turns:** each slalom gate faces away from the previous one, so larger
  offsets give sharper turns, and the course rules limit the offset (see the
  table under Gates). At 8 m with a 3 m offset (9.5 m spacing), 10 of 10 runs
  get most of the swarm through, with 100% / 97% / 90% through. The largest
  offsets at short range are untested.

## Differences from the reference code

Without gates and with default parameters, the dynamics match the reference.
Over 1000 s with 25 agents, both implementations average about 12–13 leaders,
keep a swarm radius of about 3 m and reach a mean stability of about 0.81. A few
details differ:

- `n_agents` is the total number of agents. The reference's argument was the
  side length of the square starting grid.
- Run length is given in steps (`run(n_steps)`) or in seconds (`--duration`).
- `legs_per_tenure = 4` replaces "demote once 5 goal samples were drawn". These
  give the same behaviour: in the reference, the 5th sample is drawn as the 4th
  leg ends.
- In the reference, a leader that was demoted on the same step it finished a
  leg still drew a new sample, so its next tenure started with an inflated
  count. That no longer happens.
- Quadrant coverage is computed on the post-move configuration, the same as
  stability. The reference used the pre-move one, a difference of one time step.
- `local_alignment=True` is optional and off by default. With it, the swarm
  often splits under random-walk goals: in about 4–5 of 10 Lévy or Brownian runs
  of 600 s, and in 1 of 10 correlated runs.

Two behaviours are kept as they are in the reference but are worth knowing:

- With `brown`, every leg is exactly 4 m, because the Gaussian's 99th percentile
  (≈3.3) falls below the 4 m minimum.
- The `correlated` walk's headings are centred on global 0, not on the previous
  heading, so the swarm drifts towards +x.
