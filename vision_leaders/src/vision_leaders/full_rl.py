"""Reinforcement-learning fine-tuning of a full-behaviour network (full.py) with PPO.

    python -m vision_leaders.full_rl --init models/motionnet.pt --out models/motionnet_rl.pt $G
    python -m vision_leaders.full evaluate rule models/motionnet.pt models/motionnet_rl.pt $G

Every agent runs the same policy on its own camera image, as in full.py: the
policy is the network's raw outputs (MotionNet.raw) as the mean of a Gaussian
with a learned standard deviation per output; u = u_max sigmoid(a 0) and
w = w_scale a 1. Agents decide every --decide-every steps and hold their
command in between. The deterministic policy (the mean) is the network
itself, so a fine-tuned model is an ordinary MotionNet for evaluate.

Reward, per agent and decision interval: +1 for every gate it passes
(between the posts, in the passing direction, the first time; a gate missed
before still pays when passed later, as the score counts it), and
-(--miss-penalty) for every gate it misses, as rl.py defines a miss: it
crosses the gate's line in the passing direction outside the posts (up to
rl.MISS_MARGIN beyond them) or passes a later gate first. At the end of the
run each gate neither passed nor missed costs the penalty too, and the end
counts as terminal (no bootstrapping). --team-reward times the mean of all
agents' rewards in the interval is added to each (a centralised reward:
agents gain from the group doing well). The critic sees privileged state
that the agents do not (its gates passed and missed, where the next two
open gates are, its neighbours, the swarm's centroid, the time left, and
for the team reward the swarm's share through each gate, its spread and
its largest connected group); it is only used in training, so the
agents still run fully distributed. A behaviour-cloning term on the rule's
(u, w) for the same images (the DAgger loss of full.fit), weighted by
--bc-weight, keeps the policy near the teacher.

Each iteration runs --episodes training courses (full.py's: random winding,
five gates, turns up to 90 deg; seeds from 100000 on, apart from the DAgger
seeds) in parallel, then --ppo-epochs passes over --update-samples randomly
chosen decisions, stopped early once the KL to the rollout policy passes
--target-kl (as rl.py does, after its first runs overshot). The first
--critic-warmup iterations train the critic only.

rl.py's PPO fine-tuning of the gate network never beat imitation (README):
one agent's bearing hardly steers it, so the gradient was too noisy. Here
an agent's turn rate sets its heading directly, and the cloning term and
own-gate rewards are the remedies that README names.
"""
import argparse
import math
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
from torch import nn

from .full import TEACHERS, FullSimulation, MotionNet, _done, model_params
from .options import add_gate_options
from .rl import missed_gates
from .train import random_scenario

N_FEATURES = 37
SWARM_GATES = 5   # the swarm's share through each of the first SWARM_GATES gates, for the critic
SEED0 = 100_000


def critic_features(sim, t_frac, missed=None):
    """(n, N_FEATURES) privileged state per agent for the critic; missed: (n_gates, n) gates missed so far."""
    s, gates = sim.state, sim.gates
    n, n_gates = s.n, len(gates)
    pos, heading = s.pos, s.heading
    cos_h, sin_h = np.cos(heading), np.sin(heading)

    def to_agent(v):   # (n, 2) world vectors into each agent's frame (x ahead, y to the left)
        return np.stack([v[:, 0] * cos_h + v[:, 1] * sin_h, -v[:, 0] * sin_h + v[:, 1] * cos_h], axis=1)

    centre = np.array([g.centre for g in gates])
    normal = np.array([g.normal for g in gates])
    tangent = np.array([g.tangent for g in gates])
    half = np.array([g.width / 2 for g in gates])
    passed = np.isfinite(sim.gate_pass_time)                         # (G, n)
    missed = np.zeros_like(passed) if missed is None else missed & ~passed
    done = passed | missed
    nxt = np.where(done.all(axis=0), n_gates, np.argmin(done, axis=0))
    out = []
    for k in range(2):                                               # the next two open gates, in course order
        g = nxt + k
        valid = g < n_gates
        gi = np.minimum(g, n_gates - 1)
        rel = centre[gi] - pos
        a = to_agent(rel)
        nrm = to_agent(normal[gi])
        lateral = np.einsum("nd,nd->n", pos - centre[gi], tangent[gi]) / half[gi]
        along = np.einsum("nd,nd->n", pos - centre[gi], normal[gi])
        f = np.stack([np.ones(n), a[:, 0] / 10, a[:, 1] / 10, np.linalg.norm(rel, axis=1) / 10, nrm[:, 0], nrm[:, 1],
                      np.clip(lateral, -3, 3), np.clip(along / 10, -2, 2)], axis=1)
        out.append(f * valid[:, None])
    d = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    near = (d <= sim.params.sense_range) & ~np.eye(n, dtype=bool)
    count = near.sum(axis=1)
    mean_rel = (near[:, :, None] * (pos[None] - pos[:, None])).sum(axis=1) / np.maximum(count, 1)[:, None]
    rel_h = heading[None] - heading[:, None]
    align = np.stack([(near * np.cos(rel_h)).sum(1), (near * np.sin(rel_h)).sum(1)], axis=1) / np.maximum(count, 1)[:, None]
    centroid = to_agent(pos.mean(axis=0)[None] - pos)
    frac_next = np.array([passed[min(g, n_gates - 1)].mean() if g < n_gates else 1.0 for g in nxt])
    share = np.zeros(SWARM_GATES)                                    # the whole swarm, the same for every agent
    share[:min(n_gates, SWARM_GATES)] = passed.mean(axis=1)[:SWARM_GATES]
    spread = np.sqrt(((pos - pos.mean(axis=0)) ** 2).sum(axis=1).mean())
    swarm = np.concatenate([share, [spread / 5, _largest_group(d <= sim.params.sense_range) / n]])
    out.append(np.tile(swarm, (n, 1)))
    out.append(np.stack([
        passed.mean(axis=0), missed.mean(axis=0), count / 10, *(to_agent(mean_rel) / 2).T, *align.T,
        *(centroid / 10).T, np.linalg.norm(centroid, axis=1) / 10, frac_next, s.is_leader.astype(float),
        (s.gate_target >= 0).astype(float), np.full(n, t_frac)], axis=1))
    return np.concatenate(out, axis=1).astype(np.float32)


def _largest_group(linked):
    """Size of the largest connected group of a symmetric (n, n) link matrix."""
    unseen, best = set(range(len(linked))), 0
    while unseen:
        stack, size = [unseen.pop()], 0
        while stack:
            i = stack.pop()
            size += 1
            for j in np.flatnonzero(linked[i]):
                if j in unseen:
                    unseen.remove(j)
                    stack.append(j)
        best = max(best, size)
    return best


class Critic(nn.Module):
    def __init__(self, n_in=N_FEATURES, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)[..., 0]


class _Driven(FullSimulation):
    """Driven by whatever (u, w) the episode loop set last."""
    action = None

    def commands(self):
        return self.action


def episode(seed, params, net, log_std, duration=450.0, decide_every=10, max_turn=90.0, team_reward=0.0,
            miss_penalty=1.0, teacher="full"):
    """One training course driven by the stochastic policy. Returns a dict of per-decision arrays (T, n, ...)
    and the episode's end state: feats has T + 1 entries (the last for bootstrapping), terminal is True when
    the run ended because every agent passed the last gate, and always with a miss penalty (the gates left
    open are charged at the end)."""
    rng = np.random.default_rng(seed)
    gates, state = random_scenario(rng, params, max_turn, winding_only=True)
    sim = _Driven(params=params, state=state, gates=gates, explore=False, seed=seed, check_course=False,
                  camera=net.cam, teacher=teacher)
    gen = torch.Generator().manual_seed(seed)
    std = torch.exp(log_std)
    n_steps = round(duration / params.dt)
    rec = {k: [] for k in ("images", "actions", "logp", "feats", "labels", "rewards")}
    terminal = False
    missed = np.zeros((len(gates), state.n), dtype=bool)   # sticky: a gate passed later stays missed here
    step = 0
    while step < n_steps:
        images = sim.observe()
        rec["images"].append(images)
        rec["feats"].append(critic_features(sim, step / n_steps, missed))
        u_r, w_r = sim.rule_commands()
        rec["labels"].append(np.stack([u_r, w_r], axis=1).astype(np.float32))
        with torch.no_grad():
            mean = net.raw(torch.from_numpy(images))
            a = mean + std * torch.randn(mean.shape, generator=gen)
            logp = torch.distributions.Normal(mean, std).log_prob(a).sum(-1)
            u, w = net.to_commands(a)
        rec["actions"].append(a.numpy())
        rec["logp"].append(logp.numpy())
        sim.action = (u.numpy().astype(float), w.numpy().astype(float))
        before = np.isfinite(sim.gate_pass_time).sum(axis=0)
        missed_before = missed.sum(axis=0)
        for _ in range(decide_every):
            prev = sim.state.pos.copy()
            sim.step()
            missed |= missed_gates(prev, sim.state.pos, gates, np.isfinite(sim.gate_pass_time))
            step += 1
            if _done(sim):
                terminal = True
                break
            if step >= n_steps:
                break
        r = (np.isfinite(sim.gate_pass_time).sum(axis=0) - before
             - miss_penalty * (missed.sum(axis=0) - missed_before)).astype(np.float32)
        rec["rewards"].append(r)
        if terminal:
            break
    passed = np.isfinite(sim.gate_pass_time)
    if miss_penalty:
        rec["rewards"][-1] = rec["rewards"][-1] - miss_penalty * (~passed & ~missed).sum(axis=0)
        terminal = True
    rewards = np.stack(rec.pop("rewards"))
    rec["feats"].append(critic_features(sim, step / n_steps, missed))
    out = {k: np.stack(v) for k, v in rec.items()}
    out["rewards"] = rewards + team_reward * rewards.mean(axis=1, keepdims=True)
    out.update(terminal=terminal, every=float(passed.all(axis=0).mean()), gates=float(passed.mean()),
               missed=float((missed & ~passed).mean()), seconds=step * params.dt)
    return out


def _episode_job(args):
    seed, params, state, config, cam, log_std, kwargs = args
    torch.set_num_threads(1)
    net = MotionNet(cam, **config)
    net.load_state_dict(state)
    net.eval()
    return episode(seed, params, net, log_std, **kwargs)


def advantages(rewards, values, terminal, gamma, lam):
    """GAE over (T, n) rewards; values is (T + 1, n), its last row the bootstrap (ignored if terminal)."""
    T = len(rewards)
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1], dtype=rewards.dtype)
    for t in reversed(range(T)):
        next_v = 0.0 if (terminal and t == T - 1) else values[t + 1]
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values[:-1]


def bc_loss(net, raw, labels):
    """full.fit's Huber loss on u / u_max and w / w_scale."""
    u, w = net.to_commands(raw)
    u_max, w_scale = net.config["u_max"], net.config["w_scale"]
    huber = nn.functional.huber_loss
    return huber(u / u_max, labels[:, 0] / u_max) + huber(w / w_scale, labels[:, 1] / w_scale)


def update(net, log_std, critic, batch, opt_pi, opt_v, train_policy, epochs=2, minibatch=1024, samples=200_000,
           clip=0.2, bc_weight=0.1, target_kl=0.02, gen=None):
    """PPO on batch (flat arrays): critic regression on the returns; with train_policy also the clipped policy
    loss plus bc_weight times the behaviour-cloning loss, stopping as soon as the KL to the rollout policy
    (mean over the last 20 minibatches) exceeds target_kl. Returns mean statistics and the policy steps taken."""
    n = len(batch["adv"])
    adv = torch.from_numpy(batch["adv"])
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret = torch.from_numpy(batch["ret"])
    feats = torch.from_numpy(batch["feats"])
    stats = {k: [] for k in ("value", "policy", "bc", "kl", "clipped")}
    steps, stopped = 0, False
    for _ in range(epochs):
        critic_order = torch.randperm(n, generator=gen)
        for i in range(0, n, minibatch):                         # the critic sees every sample (cheap)
            idx = critic_order[i:i + minibatch]
            loss_v = nn.functional.mse_loss(critic(feats[idx]), ret[idx])
            opt_v.zero_grad()
            loss_v.backward()
            opt_v.step()
            stats["value"].append(loss_v.item())
        if not train_policy or stopped:
            continue
        net.train()
        order = torch.randperm(n, generator=gen)[:samples]
        for i in range(0, len(order), minibatch):
            idx = order[i:i + minibatch]
            raw = net.raw(torch.from_numpy(batch["images"][idx.numpy()]))
            dist = torch.distributions.Normal(raw, torch.exp(log_std))
            logp = dist.log_prob(torch.from_numpy(batch["actions"][idx.numpy()])).sum(-1)
            ratio = torch.exp(logp - torch.from_numpy(batch["logp"][idx.numpy()]))
            a = adv[idx]
            loss_pi = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
            loss_bc = bc_loss(net, raw, torch.from_numpy(batch["labels"][idx.numpy()]))
            opt_pi.zero_grad()
            (loss_pi + bc_weight * loss_bc).backward()
            opt_pi.step()
            with torch.no_grad():
                stats["policy"].append(loss_pi.item())
                stats["bc"].append(loss_bc.item())
                stats["kl"].append((torch.log(ratio) * -1).mean().item())
                stats["clipped"].append(((ratio - 1).abs() > clip).float().mean().item())
            steps += 1
            if np.mean(stats["kl"][-20:]) > target_kl:
                stopped = True
                break
        net.eval()
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
    out["kl"] = float(np.mean(stats["kl"][-20:])) if stats["kl"] else float("nan")
    out["steps"] = steps
    return out


def flatten(episodes, critic, gamma, lam):
    """Advantages and returns per episode, then everything flattened to (N, ...)."""
    parts = {k: [] for k in ("images", "actions", "logp", "feats", "labels", "adv", "ret")}
    for ep in episodes:
        with torch.no_grad():
            values = critic(torch.from_numpy(ep["feats"])).numpy()
        adv, ret = advantages(ep["rewards"], values, ep["terminal"], gamma, lam)
        T, n = ep["rewards"].shape
        for k in ("images", "actions", "logp", "labels"):
            parts[k].append(ep[k].reshape(T * n, *ep[k].shape[2:]))
        parts["feats"].append(ep["feats"][:-1].reshape(T * n, -1))
        parts["adv"].append(adv.reshape(-1))
        parts["ret"].append(ret.reshape(-1))
    return {k: np.concatenate(v) for k, v in parts.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", required=True, help="the MotionNet to fine-tune")
    parser.add_argument("--out", required=True)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--episodes", type=int, default=20, help="training courses per iteration")
    parser.add_argument("--duration", type=float, default=450.0)
    parser.add_argument("--decide-every", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.98, help="discount per second")
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--team-reward", type=float, default=0.0)
    parser.add_argument("--miss-penalty", type=float, default=1.0,
                        help="per gate missed, and per gate left open at the end (0: none, and the end is bootstrapped)")
    parser.add_argument("--bc-weight", type=float, default=0.1)
    parser.add_argument("--teacher", choices=TEACHERS, default="full",
                        help="the rule whose (u, w) the cloning term uses (full.py; camera: what the camera sees)")
    parser.add_argument("--std", type=float, nargs=2, default=(0.5, 0.5),
                        help="initial standard deviation of the two raw outputs (u logit, w / w_scale)")
    parser.add_argument("--lr", type=float, default=3e-5, help="policy learning rate")
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--critic-warmup", type=int, default=2, help="iterations that train the critic only")
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--update-samples", type=int, default=200_000, help="decisions per policy epoch")
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.02, help="stop an update once the KL passes this")
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--lone-post-aim", choices=["post", "centre"], default="centre")
    add_gate_options(parser)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    params = model_params(args)

    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    net = MotionNet.load(args.init)
    log_std = nn.Parameter(torch.log(torch.tensor(args.std, dtype=torch.float32)))
    critic = Critic()
    opt_pi = torch.optim.Adam([*net.parameters(), log_std], lr=args.lr)
    opt_v = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
    gamma = args.gamma ** (args.decide_every * params.dt)
    out = pathlib.Path(args.out)
    kwargs = dict(duration=args.duration, decide_every=args.decide_every, team_reward=args.team_reward,
                  miss_penalty=args.miss_penalty, teacher=args.teacher)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for it in range(1, args.iterations + 1):
            t = time.time()
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            seeds = range(SEED0 + (it - 1) * args.episodes, SEED0 + it * args.episodes)
            eps = pool.map(_episode_job, [(s, params, state, net.config, net.cam, log_std.detach().clone(), kwargs)
                                          for s in seeds])
            t_roll = time.time() - t
            batch = flatten(eps, critic, gamma, args.lam)
            stats = update(net, log_std, critic, batch, opt_pi, opt_v, train_policy=it > args.critic_warmup,
                           epochs=args.ppo_epochs, samples=args.update_samples, clip=args.clip,
                           bc_weight=args.bc_weight, target_kl=args.target_kl, gen=gen)
            std = torch.exp(log_std).detach().numpy()
            print(f"it {it}: every gate {100 * np.mean([e['every'] for e in eps]):.1f}%, gates "
                  f"{100 * np.mean([e['gates'] for e in eps]):.1f}%, missed {100 * np.mean([e['missed'] for e in eps]):.1f}%, run {np.mean([e['seconds'] for e in eps]):.0f} s, "
                  f"{len(batch['adv'])} decisions; value {stats['value']:.4f} policy {stats['policy']:+.4f} "
                  f"bc {stats['bc']:.4f} {stats['steps']} steps kl {stats['kl']:.4f} clipped {stats['clipped']:.3f} std {std[0]:.3f} {std[1]:.3f} "
                  f"({t_roll:.0f} + {time.time() - t - t_roll:.0f} s)")
            if it % args.save_every == 0:
                net.save(out.with_name(f"{out.stem}_it{it}{out.suffix}"))
    net.save(out)
    torch.save({"critic": critic.state_dict(), "log_std": log_std.detach()}, out.with_suffix(".critic.pt"))
    print(f"model -> {out} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
