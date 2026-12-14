"""The whole behaviour from the camera: every agent runs the same network on
its own image, and the network's output, forward speed u and turn rate w,
drives the agent directly. It learns by cloning the rule's (u, w).

    python -m vision_leaders.full labels $G                       # the rule's commands, for the loss scales
    python -m vision_leaders.full train --out models/motionnet.pt $G
    python -m vision_leaders.full evaluate models/motionnet.pt rule $G

The teacher is emergent_leaders' rule with local alignment (agents align
with the neighbours within sense_range only, so every term of the force
comes from what is around the agent) and the gate options (options.py; goal
gain 6). Agents carry the camera's colour ring (camera.py), so an image shows
which way neighbours face. The camera is the usual 180 deg one: neighbours
behind the agent, which the rule's spacing term does count, are not in view.
train --fov DEG narrows it at the same 2.5 deg per column (an exact crop of
the 180 deg image: --fov 90 is 36 columns wide); --agents plain drops the
colour ring (agents are grey and do not show which way they face), --agents
face replaces it by a dark face over each agent's front (camera.py).

--teacher camera: the rule senses only what lies in the camera's field of
view (within its usual ranges; occlusion is ignored): neighbours for
spacing, attraction and alignment, gate posts for gate leadership (sticky
targets too), and posts for post avoidance. With the 180 deg camera that
leaves out the neighbours behind; with a narrow one, also those beside the
agent and the posts of a gate it is close to. It labels the network's
images instead of the full teacher. evaluate scores it as "rule-fovDEG"
(e.g. rule-fov90).
The rule's gate leadership (perfect gate sensing, sticky targets) only shapes
the labels; nothing but (u, w) leaves the network.

train: behaviour cloning (the rule drives; every --every steps each agent's
image is stored with the rule's (u, w)), then DAgger (the network drives,
the rule labels what it sees, and the network is retrained on all the data),
on random winding training courses (five gates 6-8 m apart, turns up to 90
deg). A run ends once every agent has passed the last gate. The model after
each stage is kept as <out>_bc.pt and <out>_dagger<i>.pt.

evaluate: the held-out winding courses of the gate networks (seeds 100-159,
five gates 7 m apart, 600 s), the share of agents through every gate, paired
per course against the first model given ("rule": the teacher itself;
"rule-global": the base model, the same rule with global alignment).
--gate-motion AMPLITUDE PERIOD moves the gates (emergent_leaders.GateMotion):
each slides along its post line, sinusoidally, with a random phase per gate
and course (the same for every model), and with --gate-swing also turns about
its centre. The models are scored as they are, zero-shot.
"""
import argparse
import json
import math
import pathlib
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import torch
from torch import nn

from emergent_leaders import GateMotion, ModelParams, Simulation
from emergent_leaders import gates as gates_mod
from emergent_leaders import motion

from .camera import CameraParams, render
from .courses import course, start
from .options import add_gate_options, gate_options
from .train import random_scenario

CAMERA = CameraParams(agent_ring=True)
AGENT_LOOKS = ("ring", "plain", "face")
TEACHERS = ("full", "camera")


def make_camera(fov=180.0, agents="ring"):
    """CAMERA with a field of view of fov [deg] at the same 2.5 deg per column, agents marked as in AGENT_LOOKS."""
    width = round(CAMERA.width * fov / math.degrees(CAMERA.fov))
    return replace(CAMERA, width=width, fov=math.radians(fov), agent_ring=agents == "ring",
                   agent_face=agents == "face")
EVAL_SEEDS = range(100, 160)
MOTION_SEED = 10_000   # + course seed: the moving gates' phases


class MotionNet(nn.Module):
    """A small CNN from one camera image to the agent's (u, w): u = u_max sigmoid(out 0), w = w_scale out 1."""

    def __init__(self, cam=CAMERA, u_max=0.1, w_scale=0.2, channels=(16, 32, 32), hidden=128):
        super().__init__()
        self.cam = cam
        self.config = dict(u_max=u_max, w_scale=w_scale, channels=tuple(channels), hidden=hidden)
        c1, c2, c3 = channels
        step = cam.fov / cam.width
        columns = cam.fov / 2 - step * (np.arange(cam.width) + 0.5)
        self.register_buffer("column_bearing",
                             torch.tensor(columns, dtype=torch.float32).expand(1, 1, cam.height, cam.width).clone())
        self.features = nn.Sequential(
            nn.Conv2d(4, c1, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        n_features = c3 * math.ceil(cam.height / 4) * math.ceil(cam.width / 4)
        self.head = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def raw(self, images):
        """images: (b, 3, height, width) uint8. Returns the head's (b, 2) outputs before squashing (see to_commands)."""
        x = images.float() / 255.0
        x = torch.cat([x, self.column_bearing.expand(len(x), -1, -1, -1)], dim=1)
        return self.head(self.features(x))

    def to_commands(self, out):
        """(u, w) from raw outputs: u = u_max sigmoid(out 0), w = w_scale out 1."""
        return self.config["u_max"] * torch.sigmoid(out[..., 0]), self.config["w_scale"] * out[..., 1]

    def forward(self, images):
        """images: (b, 3, height, width) uint8. Returns (u, w), each (b,)."""
        return self.to_commands(self.raw(images))

    @torch.no_grad()
    def predict(self, images):
        u, w = self(torch.from_numpy(images))
        return u.numpy(), w.numpy()

    def save(self, path):
        torch.save({"cam": self.cam, **self.config, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=False)
        state = data.pop("state")
        net = cls(**data)
        net.load_state_dict(state)
        return net.eval()


class FullSimulation(Simulation):
    """The rule's swarm, driven by net if given: every decide_every steps each agent renders its image and the
    network gives its (u, w), held until the next decision. The rule (leadership, labels) runs as usual. The
    camera is the network's, else camera (default CAMERA). teacher="camera": the rule senses only what lies in
    the camera's field of view (see the module docstring)."""

    def __init__(self, *args, net=None, decide_every=1, camera=None, teacher="full", **kwargs):
        if teacher not in TEACHERS:
            raise ValueError(f"teacher must be one of {TEACHERS}, got {teacher!r}")
        self.net, self.decide_every, self._held = net, decide_every, None
        self.camera = net.cam if net is not None else camera or CAMERA
        self.teacher = teacher
        super().__init__(*args, **kwargs)

    def _in_view(self, points):
        """(n, m) bool: which of the points (m, 2) lie in each agent's field of view."""
        rel = points[None, :, :] - self.state.pos[:, None, :]
        bearing = (np.arctan2(rel[..., 1], rel[..., 0]) - self.state.heading[:, None] + np.pi) % (2 * np.pi) - np.pi
        return np.abs(bearing) <= self.camera.fov / 2

    def _geometry(self):
        dist, bearing = super()._geometry()
        if self.teacher == "camera":
            dist = np.where(np.abs(bearing) <= self.camera.fov / 2, dist, np.inf)
        return dist, bearing

    def perceive_gates(self):
        if self.teacher != "camera" or not self.gates:
            return super().perceive_gates()
        s = self.state
        visible = self._in_view(self._posts).reshape(s.n, len(self.gates), 2)
        return gates_mod.gate_targets(s.pos, s.heading, self.gates, self.params, visible=visible,
                                      previous=s.gate_target, passed=np.isfinite(self.gate_pass_time))

    def extra_force(self):
        if self.teacher != "camera" or not self.params.post_avoid_sigma or not len(self._posts):
            return super().extra_force()
        return motion.post_avoidance(self.state.pos, self.state.heading, self._posts, self.params,
                                     sensed=self._in_view(self._posts))

    def observe(self):
        """Every agent's camera image of the current state."""
        return render(self.state.pos, self.state.heading, self.gates, self.params.post_radius, self.camera)[0]

    def commands(self):
        if self.net is None:
            return self.rule_commands()
        if self._held is None or self.step_count % self.decide_every == 0:
            self._held = self.net.predict(self.observe())
        return self._held


def model_params(args):
    """The teacher's ModelParams: the gate options with local alignment."""
    return replace(gate_options(ModelParams(sigma_leader=0.7, lone_post_aim=args.lone_post_aim), args),
                   local_alignment=True)


def _done(sim):
    return np.isfinite(sim.gate_pass_time[-1]).all()


def rollout(seed, params, net=None, duration=450.0, every=20, max_turn=90.0, decide_every=1, cam=None,
            teacher="full"):
    """(images, u, w): every agent's image and the teacher's command, every `every` steps of one training run;
    the images are net's camera's, else cam's (default CAMERA)."""
    rng = np.random.default_rng(seed)
    gates, state = random_scenario(rng, params, max_turn, winding_only=True)
    sim = FullSimulation(params=params, state=state, gates=gates, explore=False, seed=seed, check_course=False,
                         net=net, decide_every=decide_every, camera=cam, teacher=teacher)
    images, us, ws = [], [], []
    for step in range(round(duration / params.dt)):
        if step % every == 0:
            images.append(sim.observe())
            u, w = sim.rule_commands()
            us.append(u)
            ws.append(w)
        sim.step()
        if _done(sim):
            break
    return np.concatenate(images), np.concatenate(us).astype(np.float32), np.concatenate(ws).astype(np.float32)


def _rollout_job(args):
    seed, params, net_state, net_config, cam, duration, every, max_turn, decide_every, teacher = args
    torch.set_num_threads(1)
    net = None
    if net_state is not None:
        net = MotionNet(cam, **net_config)
        net.load_state_dict(net_state)
        net.eval()
    return rollout(seed, params, net, duration, every, max_turn, decide_every, cam, teacher)


def collect(seeds, params, net=None, duration=450.0, every=20, max_turn=90.0, decide_every=1, workers=20, cam=None,
            teacher="full"):
    """rollout on every seed; the images are net's camera's, else cam's (default CAMERA)."""
    state = None if net is None else {k: v.cpu() for k, v in net.state_dict().items()}
    cam = net.cam if net is not None else cam or CAMERA
    jobs = [(s, params, state, None if net is None else net.config, cam, duration,
             every, max_turn, decide_every, teacher) for s in seeds]
    with Pool(workers) as pool:
        parts = pool.map(_rollout_job, jobs)
    return tuple(np.concatenate(x) for x in zip(*parts))


DATA_FIELDS = ("images", "u", "w")


def save_data(directory, data, next_seed):
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, x in zip(DATA_FIELDS, data):
        np.save(directory / f"{name}.npy", x)
    (directory / "meta.json").write_text(json.dumps({"next_seed": next_seed}))


def load_data(directory):
    directory = pathlib.Path(directory)
    data = tuple(np.load(directory / f"{name}.npy") for name in DATA_FIELDS)
    return data, json.loads((directory / "meta.json").read_text())["next_seed"]


def fit(net, data, epochs=6, batch=512, lr=1e-3, seed=0, log=print):
    """Huber loss on u / u_max and w / w_scale; 10% held out for the reported validation numbers."""
    images, u, w = (torch.from_numpy(x) for x in data)
    u_max, w_scale = net.config["u_max"], net.config["w_scale"]
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(u), generator=gen)
    n_val = len(order) // 10
    val, train = order[:n_val], order[n_val:]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    huber = nn.HuberLoss(delta=1.0)

    def loss_of(pu, pw, idx):
        return huber(pu / u_max, u[idx] / u_max) + huber(pw / w_scale, w[idx] / w_scale)

    for epoch in range(epochs):
        net.train()
        for i in range(0, len(train), batch):
            idx = train[i:i + batch]
            opt.zero_grad()
            loss_of(*net(images[idx]), idx).backward()
            opt.step()
        train = train[torch.randperm(len(train), generator=gen)]
        net.eval()
        with torch.no_grad():
            parts = [net(images[val[i:i + 4096]]) for i in range(0, len(val), 4096)]
            pu, pw = (torch.cat(p) for p in zip(*parts))
            loss = loss_of(pu, pw, val).item()
            eu, ew = (pu - u[val]).abs(), torch.rad2deg((pw - w[val]).abs())
            r = torch.corrcoef(torch.stack([pw, w[val]]))[0, 1].item()
        log(f"  epoch {epoch + 1}: val loss {loss:.4f}, u error median {100 * eu.median().item():.2f} cm/s "
            f"(90th pct {100 * eu.quantile(0.9).item():.2f}), w error median {ew.median().item():.1f} deg/s "
            f"(90th pct {ew.quantile(0.9).item():.1f}), w correlation {r:.3f}")
    return net


def is_rule(spec):
    """The teacher "rule", the base model "rule-global" (global alignment) or a camera teacher "rule-fovDEG"."""
    return spec in ("rule", "rule-global") or spec.startswith("rule-fov")


def score(spec, seed, params, decide_every=1, motion=None):
    """Share of the agents through every gate of held-out course seed; spec is a rule (is_rule) or a model
    path. motion: dict(amplitude [m], period [s], swing [rad]) for moving gates (GateMotion), with random phases
    that depend on the seed only, so every spec sees the same motion on a course."""
    torch.set_num_threads(1)
    net = None if is_rule(spec) else MotionNet.load(spec)
    teacher, camera = "full", None
    if spec == "rule-global":
        params = replace(params, local_alignment=False)
    elif spec.startswith("rule-fov"):
        teacher, camera = "camera", make_camera(float(spec[len("rule-fov"):]))
    gates = course("winding", 5, seed, 7.0, params=params)
    gate_motion = None
    if motion:
        gate_motion = GateMotion.random(len(gates), np.random.default_rng(MOTION_SEED + seed), **motion)
    sim = FullSimulation(params=params, state=start(seed), gates=gates, explore=False, seed=seed, check_course=False,
                         net=net, decide_every=decide_every, gate_motion=gate_motion, teacher=teacher, camera=camera)
    for _ in range(round(600.0 / params.dt)):
        sim.step()
        if _done(sim):
            break
    passed = np.isfinite(sim.gate_pass_time)
    return passed.mean(axis=1), float(passed.all(axis=0).mean())


def _score_job(args):
    return score(*args)


def evaluate(specs, params, decide_every=1, workers=20, seeds=EVAL_SEEDS, log=print, motion=None, save=None):
    jobs = [(s, seed, params, decide_every, motion) for s in specs for seed in seeds]
    with Pool(workers) as pool:
        out = pool.map(_score_job, jobs)
    k = len(seeds)
    results = {s: out[i * k:(i + 1) * k] for i, s in enumerate(specs)}
    every = {s: np.array([o[1] for o in r]) for s, r in results.items()}
    ref = specs[0]
    for s in specs:
        gates = 100 * np.mean([o[0] for o in results[s]], axis=0)
        e = every[s]
        line = (f"{s:32s}: through {np.round(gates).astype(int)}%  every gate {100 * e.mean():.1f} ± "
                f"{100 * e.std(ddof=1) / np.sqrt(k):.1f}%  all 25 {int((e == 1).sum())} / {k}")
        if s != ref:
            d = e - every[ref]
            line += f"  vs {ref}: {100 * d.mean():+.1f} ± {100 * d.std(ddof=1) / np.sqrt(k):.1f}"
        log(line)
    if save:
        with open(save, "w") as f:
            json.dump(dict(seeds=list(seeds), motion=motion, decide_every=decide_every,
                           results={s: dict(every=[o[1] for o in r], gates=[list(map(float, o[0])) for o in r])
                                    for s, r in results.items()}), f)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    labels = sub.add_parser("labels", help="the rule's (u, w) on a few teacher-driven training runs")
    labels.add_argument("--runs", type=int, default=20)
    train = sub.add_parser("train")
    train.add_argument("--out", required=True)
    train.add_argument("--bc-runs", type=int, default=20)
    train.add_argument("--dagger-iters", type=int, default=5)
    train.add_argument("--dagger-runs", type=int, default=30)
    train.add_argument("--duration", type=float, default=450.0, help="simulated time per run at most [s]")
    train.add_argument("--every", type=int, default=20, help="store every agent's image every this many steps")
    train.add_argument("--epochs", type=int, default=6)
    train.add_argument("--first-epochs", type=int, default=None,
                       help="epochs of the first fit (behaviour cloning or on --data); default --epochs")
    train.add_argument("--w-scale", type=float, default=0.2, help="turn rate scale of the output and loss [rad/s]")
    train.add_argument("--channels", type=int, nargs=3, default=(16, 32, 32))
    train.add_argument("--hidden", type=int, default=128)
    train.add_argument("--fov", type=float, default=180.0, help="camera field of view [deg], 2.5 deg per column")
    train.add_argument("--teacher", choices=TEACHERS, default="full",
                       help="camera: the rule senses only what lies in the camera's field of view")
    train.add_argument("--agents", choices=AGENT_LOOKS, default="ring",
                       help="how agents look: colour ring (heading by colour), plain grey, or grey with a dark face")
    train.add_argument("--init", default=None, help="start from this model (no behaviour-cloning fit)")
    train.add_argument("--save-data", default=None, help="directory to keep the training data in, after each stage")
    train.add_argument("--data", default=None, help="start from this data instead of behaviour-cloning runs")
    ev = sub.add_parser("evaluate")
    ev.add_argument("models", nargs="+", help='model files, "rule", "rule-global" or "rule-fovDEG" (the camera '
                    'teacher); the first is the reference')
    ev.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "COUNT"), default=None,
                    help="other courses than the held-out 100-159, e.g. 200 60 to pick a checkpoint on")
    ev.add_argument("--gate-motion", type=float, nargs=2, metavar=("AMPLITUDE", "PERIOD"), default=None,
                    help="moving gates: each slides along its post line by AMPLITUDE [m] with PERIOD [s]")
    ev.add_argument("--gate-swing", type=float, default=0.0,
                    help="moving gates also turn about their centre by this much [deg] (with --gate-motion)")
    ev.add_argument("--save", default=None, help="write every course's result to this JSON file")
    for p in (labels, train, ev):
        p.add_argument("--decide-every", type=int, default=1, help="the network decides every this many steps")
        p.add_argument("--workers", type=int, default=20)
        p.add_argument("--lone-post-aim", choices=["post", "centre"], default="centre")
        add_gate_options(p)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    params = model_params(args)

    if args.command == "evaluate":
        seeds = EVAL_SEEDS if args.seeds is None else range(args.seeds[0], args.seeds[0] + args.seeds[1])
        motion = None
        if args.gate_motion:
            motion = dict(amplitude=args.gate_motion[0], period=args.gate_motion[1],
                          swing=math.radians(args.gate_swing))
        evaluate(args.models, params, args.decide_every, args.workers, seeds, motion=motion, save=args.save)
        return
    if args.command == "labels":
        _, u, w = collect(range(args.runs), params, every=20, workers=args.workers)
        wd = np.degrees(w)
        print(f"{len(u)} samples; u: at u_max {np.mean(u >= params.u_max - 1e-9):.0%}, at 0 {np.mean(u <= 1e-9):.0%}, "
              f"median {100 * np.median(u):.1f} cm/s; |w| percentiles 50/90/99/99.9: "
              + " / ".join(f"{np.percentile(np.abs(wd), q):.0f}" for q in (50, 90, 99, 99.9)) + " deg/s")
        return

    torch.manual_seed(0)
    out = pathlib.Path(args.out)
    stage = lambda name: out.with_name(f"{out.stem}_{name}{out.suffix}")   # noqa: E731
    t0 = time.time()
    cam = make_camera(args.fov, args.agents)
    common = dict(duration=args.duration, every=args.every, decide_every=args.decide_every, workers=args.workers,
                  teacher=args.teacher)
    if args.data:
        data, seed = load_data(args.data)
        print(f"loaded {len(data[1])} images from {args.data}")
    else:
        seed = args.bc_runs
        data = collect(range(args.bc_runs), params, cam=cam, **common)
        print(f"behaviour cloning: {len(data[1])} images ({time.time() - t0:.0f} s)")
        if args.save_data:
            save_data(args.save_data, data, seed)
    if args.init:
        net = MotionNet.load(args.init)
        assert net.cam == cam or (args.fov, args.agents) == (180.0, "ring"), "--init model has another camera"
    else:
        net = MotionNet(cam, u_max=params.u_max, w_scale=args.w_scale, channels=args.channels, hidden=args.hidden)
        fit(net, data, epochs=args.first_epochs or args.epochs)
        net.save(stage("bc"))
    for it in range(1, args.dagger_iters + 1):
        t = time.time()
        new = collect(range(seed, seed + args.dagger_runs), params, net, **common)
        seed += args.dagger_runs
        data = tuple(np.concatenate([a, b]) for a, b in zip(data, new))
        print(f"DAgger {it}: +{len(new[1])} images, {len(data[1])} in total ({time.time() - t:.0f} s)")
        if args.save_data:
            save_data(args.save_data, data, seed)
        fit(net, data, epochs=args.epochs)
        net.save(stage(f"dagger{it}"))
    net.save(out)
    print(f"model -> {out} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
