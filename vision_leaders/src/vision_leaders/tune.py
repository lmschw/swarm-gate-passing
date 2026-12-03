"""Tune a few settings shared by the whole swarm around a trained GoalNet with CMA-ES.

    python -m vision_leaders.tune controller --model models/goalnet_r6_turn90.pt --out models/tuned.json $G
    python -m vision_leaders.tune controller --fix goal_gain --model models/goalnet_r6_gain6.pt --out models/tuned.json $G
    python -m vision_leaders.tune weights --model models/goalnet_r6_turn90.pt --out models/goalnet_tuned.pt $G

Per-agent policy gradients barely see the network's choices (one agent's
bearing hardly moves it; see the README), but a change every agent makes for
a whole run does show. So this searches a handful of whole-swarm settings,
each candidate scored by the share of the agents through every gate.

- controller: settings around the network, kept in a JSON file (Tuned.load):
  the lead and near thresholds (applied to the network's probabilities),
  the leaders' goal_gain (a motion-model parameter), and a bearing offset and
  scale (bearing' = scale * bearing + offset).
- weights: an affine change of the network's last layer, written as a model:
  shifts of the lead and near logits' biases, scales of those two rows, a
  rotation of the (sin, cos) rows (a bearing offset) and shifts of their
  biases.

--fix NAME holds a setting at its default (the goal gain at the gate
options', 6 unless --goal-gain says otherwise).

Every generation draws its own training courses, shared by all candidates:
five-gate winding courses 7 m apart with turns up to 90 deg (as evaluate.py's
winding suite) on seeds disjoint from its; the network decides every
--decide-every steps. Each generation also scores the untuned network and the
current mean on the same courses; the mean is saved to --out after every
generation. A run stops once every agent has passed the
last gate, or once no agent has led for 60 s.
"""
import argparse
import functools
import json
import math
import sys
import time
from dataclasses import dataclass, asdict, replace
from multiprocessing import Pool

import cma
import numpy as np
import torch

from emergent_leaders import ModelParams

from .courses import course, start
from .network import GoalNet
from .options import add_gate_options, gate_options
from .simulation import VisionSimulation

TRAIN_SEED = 20_000
DURATION = 600.0


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class Controller:
    lead_threshold: float = 0.5
    near_threshold: float = 0.5
    goal_gain: float | None = None   # None: the params' own
    bearing_offset: float = 0.0   # [deg]
    bearing_scale: float = 1.0


CONTROLLER_BOUNDS = {"lead_threshold": (0.2, 0.8), "near_threshold": (0.2, 0.8), "goal_gain": (2.0, 10.0),
                     "bearing_offset": (-20.0, 20.0), "bearing_scale": (0.6, 1.6)}


@dataclass(frozen=True)
class LastLayer:
    lead_shift: float = 0.0
    near_shift: float = 0.0
    lead_scale: float = 1.0
    near_scale: float = 1.0
    rotation: float = 0.0         # [deg], turns every bearing by this much
    sin_shift: float = 0.0
    cos_shift: float = 0.0


WEIGHT_BOUNDS = {"lead_shift": (-3.0, 3.0), "near_shift": (-3.0, 3.0), "lead_scale": (0.5, 2.0),
                 "near_scale": (0.5, 2.0), "rotation": (-20.0, 20.0), "sin_shift": (-0.3, 0.3),
                 "cos_shift": (-0.3, 0.3)}


class Tuned:
    """A GoalNet behind controller settings; predict() as GoalNet's, so VisionSimulation can drive with it."""

    def __init__(self, net, controller=Controller()):
        self.net, self.controller = net, controller
        self.memory, self.near, self.config, self.cam = net.memory, net.near, net.config, net.cam

    def predict(self, images, prev=None):
        c = self.controller
        prob, bearing, near = self.net.predict(images, prev)
        prob = _sigmoid(_logit(prob) - _logit(c.lead_threshold))   # threshold c -> 0.5
        if near is not None:
            near = _sigmoid(_logit(near) - _logit(c.near_threshold))
        bearing = c.bearing_scale * bearing + math.radians(c.bearing_offset)
        return prob, (bearing + math.pi) % (2 * math.pi) - math.pi, near

    def model_params(self, params):
        gain = self.controller.goal_gain
        return params if gain is None else replace(params, goal_gain=gain)

    def save(self, path, model_path):
        with open(path, "w") as f:
            json.dump({"model": model_path, **asdict(self.controller)}, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(GoalNet.load(d.pop("model")).eval(), Controller(**d))


def apply_last_layer(net, change):
    """A copy of net with its last layer changed (outputs: lead logit, sin, cos, near logit)."""
    if net.memory:
        raise ValueError("weights tuning is for networks without memory")
    out = GoalNet(net.cam, **net.config)
    out.load_state_dict(net.state_dict())
    last = out.head[-1]
    r = math.radians(change.rotation)
    with torch.no_grad():
        w, b = last.weight.clone(), last.bias.clone()
        last.weight[0], last.bias[0] = change.lead_scale * w[0], change.lead_scale * b[0] + change.lead_shift
        # (s, c) -> (s cos r + c sin r, c cos r - s sin r) turns atan2(s, c) by +r
        last.weight[1] = w[1] * math.cos(r) + w[2] * math.sin(r)
        last.weight[2] = w[2] * math.cos(r) - w[1] * math.sin(r)
        last.bias[1] = b[1] * math.cos(r) + b[2] * math.sin(r) + change.sin_shift
        last.bias[2] = b[2] * math.cos(r) - b[1] * math.sin(r) + change.cos_shift
        if out.near:
            last.weight[3], last.bias[3] = change.near_scale * w[3], change.near_scale * b[3] + change.near_shift
    return out.eval()


def _free(kind, fixed):
    bounds = CONTROLLER_BOUNDS if kind == "controller" else WEIGHT_BOUNDS
    return {n: b for n, b in bounds.items() if n not in fixed}


def to_settings(x, kind, base=None, fixed=()):
    """x in [0, 1]^k over the settings not in fixed -> settings; fixed ones are base's (default: the defaults)."""
    base = base or (Controller() if kind == "controller" else LastLayer())
    return replace(base, **{n: lo + float(np.clip(v, 0, 1)) * (hi - lo)
                            for (n, (lo, hi)), v in zip(_free(kind, fixed).items(), x)})


def from_settings(settings, kind, fixed=()):
    return np.array([(getattr(settings, n) - lo) / (hi - lo) for n, (lo, hi) in _free(kind, fixed).items()])


@functools.lru_cache(maxsize=2)
def _net(path):
    torch.set_num_threads(1)
    return GoalNet.load(path).eval()


def score(model_path, kind, settings, params, seed, decide_every=10):
    """Share of the agents through every gate of one training course."""
    net = _net(model_path)
    if kind == "controller":
        driver = Tuned(net, settings)
        params = driver.model_params(params)
    else:
        driver = apply_last_layer(net, settings)
    gates = course("winding", 5, seed, 7.0, params=params)
    sim = VisionSimulation(params=params, state=start(seed), gates=gates, explore=False, seed=seed,
                           check_course=False, net=driver, decide_every=decide_every)
    idle, seen = 0.0, False
    for _ in range(round(DURATION / params.dt)):
        sim.step()
        passed = np.isfinite(sim.gate_pass_time)
        if passed[-1].all():
            break
        leads = (sim.state.gate_target >= 0).any()
        seen |= leads
        idle = 0.0 if leads else idle + params.dt
        if seen and idle > 60.0:
            break
    return float(np.isfinite(sim.gate_pass_time).all(axis=0).mean())


def _job(args):
    return score(*args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["controller", "weights"])
    parser.add_argument("--model", required=True, help="GoalNet to tune around")
    parser.add_argument("--out", required=True, help="JSON (controller) or model file (weights)")
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--popsize", type=int, default=8)
    parser.add_argument("--courses", type=int, default=24, help="training courses per generation")
    parser.add_argument("--sigma0", type=float, default=0.15, help="initial step size (settings scaled to [0, 1])")
    parser.add_argument("--decide-every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lone-post-aim", choices=["post", "centre"], default="centre")
    parser.add_argument("--fix", nargs="+", default=[], metavar="NAME", help="settings held at their defaults")
    add_gate_options(parser)
    args = parser.parse_args(argv)
    names = CONTROLLER_BOUNDS if args.kind == "controller" else WEIGHT_BOUNDS
    if unknown := set(args.fix) - set(names):
        parser.error(f"--fix: unknown {args.kind} settings {sorted(unknown)}")
    sys.stdout.reconfigure(line_buffering=True)

    params = gate_options(ModelParams(sigma_leader=0.7, lone_post_aim=args.lone_post_aim), args)
    default = Controller(goal_gain=params.goal_gain) if args.kind == "controller" else LastLayer()
    x0 = from_settings(default, args.kind, args.fix)
    settings_of = functools.partial(to_settings, kind=args.kind, base=default, fixed=args.fix)
    es = cma.CMAEvolutionStrategy(x0, args.sigma0, {"bounds": [0, 1], "popsize": args.popsize,
                                                     "seed": args.seed + 1, "verbose": -9})
    with Pool(args.workers) as pool:
        for gen in range(args.generations):
            t0 = time.time()
            seeds = [TRAIN_SEED + (args.seed * 1000 + gen) * args.courses + c for c in range(args.courses)]
            xs = es.ask()
            settings = [settings_of(x) for x in [*xs, x0, es.mean]]
            jobs = [(args.model, args.kind, s, params, seed, args.decide_every) for s in settings for seed in seeds]
            f = np.array(pool.map(_job, jobs)).reshape(len(settings), len(seeds))
            es.tell(xs, list(-f[:len(xs)].mean(axis=1)))
            d = f[-1] - f[-2]   # this generation's mean vs untuned, paired per course
            mean = settings_of(es.mean)
            print(f"gen {gen + 1:3d}: best {f[:len(xs)].mean(axis=1).max():.3f}  population "
                  f"{f[:len(xs)].mean():.3f}  untuned {f[-2].mean():.3f}  mean {f[-1].mean():.3f} "
                  f"({100 * d.mean():+.1f} ± {100 * d.std(ddof=1) / np.sqrt(len(d)):.1f})  step {es.sigma:.3f}  "
                  + " ".join(f"{k} {v:.3g}" for k, v in asdict(mean).items()) + f"  ({time.time() - t0:.0f} s)")
            _save(args, mean)   # after every generation, so a stopped run keeps its latest mean
    print(f"{args.kind} -> {args.out}")


def _save(args, settings):
    if args.kind == "controller":
        Tuned(_net(args.model), settings).save(args.out, args.model)
    else:
        apply_last_layer(_net(args.model), settings).save(args.out)


if __name__ == "__main__":
    main()
