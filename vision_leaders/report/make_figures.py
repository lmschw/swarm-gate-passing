"""Figures for report/main.tex, from the logs and score files in models/.

    cd vision_leaders && python report/make_figures.py

Writes report/figures/*.pdf. The camera figure runs the teacher on one
training course (a few seconds of CPU); everything else only reads text files.
"""
import argparse
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "report" / "figures"

# Okabe-Ito, fixed order: teacher, small, large, RL, RL + miss penalty
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
TEACHER, SMALL, LARGE, RL, MISS = "#222222", "#E69F00", "#0072B2", "#009E73", "#D55E00"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
WIDTH = 6.3   # \textwidth of an 11pt article with 2.5 cm margins, in inches

LINE = re.compile(r"^(\S+)\s*: through \[([\d ]+)\]%\s+every gate ([\d.]+) ± ([\d.]+)%\s+all 25 (\d+) / 60"
                  r"(?:\s+vs \S+: ([+-][\d.]+) ± ([\d.]+))?")


def scores(path):
    """{name: dict(gates, every, se, all25, diff, diff_se)} from an evaluate output."""
    out = {}
    for line in open(path):
        m = LINE.match(line)
        if m:
            out[m[1]] = dict(gates=[int(g) for g in m[2].split()], every=float(m[3]), se=float(m[4]),
                             all25=int(m[5]), diff=float(m[6]) if m[6] else None,
                             diff_se=float(m[7]) if m[7] else None)
    return out


def rl_log(path):
    """Per-iteration arrays from a full_rl log."""
    rows = []
    for line in open(path):
        m = re.match(r"it (\d+): every gate ([\d.]+)%, gates ([\d.]+)%", line)
        if not m:
            continue
        kl = re.search(r"kl ([\d.na]+)", line)
        bc = re.search(r"bc ([\d.na]+)", line)
        std = re.search(r"std ([\d.]+) ([\d.]+)", line)
        rows.append((int(m[1]), float(m[2]), float(m[3]), float(kl[1]), float(bc[1]),
                     float(std[1]), float(std[2])))
    a = np.array(rows)
    return dict(it=a[:, 0], every=a[:, 1], gates=a[:, 2], kl=a[:, 3], bc=a[:, 4], std_u=a[:, 5], std_w=a[:, 6])


def train_log(path):
    """[(stage, images, [(val loss, w correlation) per epoch])] from a full train log."""
    stages, current = [], None
    for line in open(path):
        m = re.match(r"(behaviour cloning|DAgger (\d+)): .*?(\d+) (?:images|in total)", line)
        if line.startswith("loaded"):
            current = ("fit", int(re.search(r"loaded (\d+)", line)[1]), [])
            stages.append(current)
        elif line.startswith("behaviour cloning"):
            current = ("bc", int(re.search(r"(\d+) images", line)[1]), [])
            stages.append(current)
        elif line.startswith("DAgger"):
            m = re.match(r"DAgger (\d+): \+\d+ images, (\d+) in total", line)
            current = (f"dagger{m[1]}", int(m[2]), [])
            stages.append(current)
        else:
            m = re.search(r"val loss ([\d.]+).*w correlation ([\d.]+)", line)
            if m and current is not None:
                current[2].append((float(m[1]), float(m[2])))
    return stages


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("->", OUT / f"{name}.pdf")


def fig_camera():
    """Top-down snapshot of the teacher-driven swarm and two agents' camera images."""
    from emergent_leaders.motion import wrap_to_pi  # noqa: F401  (import check only)
    from vision_leaders.full import CAMERA, FullSimulation, model_params
    from vision_leaders.options import add_gate_options
    from vision_leaders.train import random_scenario

    parser = argparse.ArgumentParser()
    parser.add_argument("--lone-post-aim", default="centre")
    add_gate_options(parser)
    args = parser.parse_args("--sense-range 6 --sticky-targets --sticky-half-angle 90 --loose-radius 3.5 "
                             "--post-avoid 0.3".split())
    params = model_params(args)
    seed = 100_003
    gates, state = random_scenario(np.random.default_rng(seed), params, 90.0, winding_only=True)
    sim = FullSimulation(params=params, state=state, gates=gates, explore=False, seed=seed, check_course=False)
    while np.isfinite(sim.gate_pass_time[1]).mean() < 0.3:
        sim.step()
    pos, heading = sim.state.pos.copy(), sim.state.heading.copy()
    images = sim.observe()
    nxt = gates[2]
    # the agent closest to the next gate, and one in the middle of the swarm
    a = int(np.argmin(np.linalg.norm(pos - np.asarray(nxt.centre), axis=1)))
    b = int(np.argmin(np.linalg.norm(pos - pos.mean(0), axis=1)))
    if b == a:
        b = int(np.argsort(np.linalg.norm(pos - pos.mean(0), axis=1))[1])

    fig = plt.figure(figsize=(WIDTH, 3.4))
    ax = fig.add_axes([0.0, 0.0, 0.42, 1.0])
    for k, g in enumerate(gates):
        p = g.posts
        ax.plot(p[:, 0], p[:, 1], color=GRID, lw=1, zorder=1)
        ax.scatter(p[:, 0], p[:, 1], s=22, color="#E69F00", edgecolor=INK, lw=0.4, zorder=3)
        ax.annotate(str(k + 1), np.asarray(g.centre) + 0.9 * g.tangent, color=MUTED, fontsize=7,
                    ha="center", va="center")
    ax.quiver(pos[:, 0], pos[:, 1], np.cos(heading), np.sin(heading), color=MUTED, scale=22, width=0.005,
              headwidth=4, zorder=4)
    for agent, colour, label in ((a, RL, "A"), (b, LARGE, "B")):
        ax.scatter(*pos[agent], s=60, facecolor="none", edgecolor=colour, lw=1.4, zorder=5)
        wedge = np.linspace(heading[agent] - np.pi / 2, heading[agent] + np.pi / 2, 30)
        r = 1.2
        ax.fill(np.r_[pos[agent, 0], pos[agent, 0] + r * np.cos(wedge)],
                np.r_[pos[agent, 1], pos[agent, 1] + r * np.sin(wedge)], color=colour, alpha=0.12, lw=0, zorder=2)
        ax.annotate(label, pos[agent] + np.array([-0.25, 0.3]), color=colour, fontsize=8, weight="bold")
    ax.set_aspect("equal")
    allxy = np.r_[np.concatenate([g.posts for g in gates[1:3]]), pos[np.linalg.norm(pos - np.median(pos, 0), axis=1) < 6]]
    lo, hi = allxy.min(0) - 1.0, allxy.max(0) + 1.0
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.plot([hi[0] - 1.2, hi[0] - 0.2], [lo[1] + 0.3] * 2, color=INK, lw=1.2)
    ax.text(hi[0] - 0.7, lo[1] + 0.4, "1 m", ha="center", va="bottom", fontsize=7, color=INK)

    for row, (agent, colour, label) in enumerate(((a, RL, "A"), (b, LARGE, "B"))):
        axc = fig.add_axes([0.47, 0.56 - 0.47 * row, 0.53, 0.53 * CAMERA.height / CAMERA.width * WIDTH / 3.4 * 1.0])
        axc.imshow(images[agent].transpose(1, 2, 0), interpolation="nearest",
                   extent=(90, -90, -CAMERA.height * 1.25, CAMERA.height * 1.25))
        axc.set_xticks([90, 45, 0, -45, -90])
        axc.set_xticklabels(["90° left", "45°", "0°", "45°", "90° right"])
        axc.set_yticks([])
        axc.grid(False)
        for s in axc.spines.values():
            s.set_visible(True)
            s.set_color(colour)
            s.set_linewidth(1.4)
        axc.set_title(f"agent {label}'s camera (72 × 16 px, 180°)", loc="left", color=INK)
    save(fig, "camera")


def fig_dagger():
    """Small network: the validation loss falls steadily while the closed-loop score swings."""
    small = train_log(MODELS / "train_full.log") + train_log(MODELS / "train_full_more.log")[1:]
    big = train_log(MODELS / "train_full_big.log")
    val = scores(MODELS / "eval_full_val.txt")
    small_names = {5: "models/motionnet.pt", 6: "models/motionnet_more_dagger1.pt",
                   7: "models/motionnet_more_dagger2.pt", 8: "models/motionnet_more_dagger3.pt",
                   9: "models/motionnet_more_dagger4.pt", 10: "models/motionnet_more.pt"}
    big_names = {0: "models/motionnet_big_bc.pt", **{k: f"models/motionnet_big_dagger{k}.pt" for k in range(1, 6)}}
    # held-out test scores of the small network's first rounds (round 0 = behaviour cloning only)
    test_early = {0: (27.1, 2.2), 1: (9.2, 1.9), 3: (49.3, 3.2), 5: (73.8, 4.2)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
    # left: validation loss at the end of each round
    small_loss = [s[2][-1][0] for s in small]
    big_loss = [s[2][-1][0] for s in big]
    ax1.plot(range(0, len(small_loss)), small_loss, "o-", color=SMALL, label="small (0.31M)")
    ax1.plot(range(0, len(big_loss)), big_loss, "s-", color=LARGE, label="large (2.45M)")
    ax1.set_xlabel("DAgger round (0 = first fit)")
    ax1.set_ylabel("held-out image loss (Huber)")
    ax1.set_title("(a) imitation loss after each round", loc="left")
    ax1.set_xticks(range(0, 11))
    ax1.legend()
    ax1.annotate("cloning only:\nteacher's states", (0, small_loss[0]), xytext=(1.2, 0.3),
                 fontsize=7, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    # right: closed-loop score
    r = sorted(small_names)
    ax2.errorbar(r, [val[small_names[k]]["every"] for k in r], [val[small_names[k]]["se"] for k in r],
                 fmt="o-", color=SMALL, capsize=2, label="small, validation courses")
    r0 = sorted(test_early)
    ax2.errorbar(r0, [test_early[k][0] for k in r0], [test_early[k][1] for k in r0], fmt="o:", color=SMALL,
                 mfc="white", capsize=2, label="small, held-out courses")
    rb = sorted(big_names)
    ax2.errorbar(rb, [val[big_names[k]]["every"] for k in rb], [val[big_names[k]]["se"] for k in rb],
                 fmt="s-", color=LARGE, capsize=2, label="large, validation courses")
    ax2.axhline(val["rule"]["every"], color=TEACHER, ls="--", lw=1)
    ax2.text(10.3, val["rule"]["every"] + 1.5, "teacher (validation)", ha="right", va="bottom", fontsize=7, color=TEACHER)
    ax2.set_xlabel("DAgger round (0 = first fit)")
    ax2.set_ylabel("agents through every gate [%]")
    ax2.set_title("(b) closed-loop score", loc="left")
    ax2.set_xticks(range(0, 11))
    ax2.set_ylim(0, 100)
    ax2.legend(loc="lower right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "dagger")


def fig_test():
    """Held-out courses: every network that was scored there, against the teacher."""
    test = {**scores(MODELS / "eval_full_test.txt"), **scores(MODELS / "eval_rl_test.txt"),
            **scores(MODELS / "eval_rlmiss_test.txt")}
    rows = [
        ("teacher (rule)", 93.4, 1.3, 24, TEACHER),
        ("small, cloning only", 27.1, 2.2, 0, SMALL),
        ("small, round 5", 73.8, 4.2, 9, SMALL),
        ("small, round 7 (picked)", test["models/motionnet_more_dagger2.pt"]["every"],
         test["models/motionnet_more_dagger2.pt"]["se"], test["models/motionnet_more_dagger2.pt"]["all25"], SMALL),
        ("small, round 10", 68.5, 4.0, 1, SMALL),
        ("large, round 2 (picked)", test["models/motionnet_big_dagger2.pt"]["every"],
         test["models/motionnet_big_dagger2.pt"]["se"], test["models/motionnet_big_dagger2.pt"]["all25"], LARGE),
        ("large, round 5", test["models/motionnet_big.pt"]["every"], test["models/motionnet_big.pt"]["se"],
         test["models/motionnet_big.pt"]["all25"], LARGE),
        ("+ PPO, iteration 27 (picked)", test["models/motionnet_big_rl_it27.pt"]["every"],
         test["models/motionnet_big_rl_it27.pt"]["se"], test["models/motionnet_big_rl_it27.pt"]["all25"], RL),
        ("+ PPO, iteration 30", test["models/motionnet_big_rl.pt"]["every"], test["models/motionnet_big_rl.pt"]["se"],
         test["models/motionnet_big_rl.pt"]["all25"], RL),
        ("+ PPO + miss penalty, it. 18 (picked)", test["models/motionnet_big_rlmiss_it18.pt"]["every"],
         test["models/motionnet_big_rlmiss_it18.pt"]["se"], test["models/motionnet_big_rlmiss_it18.pt"]["all25"],
         MISS),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    y = np.arange(len(rows))[::-1]
    for yi, (name, v, se, n25, c) in zip(y, rows):
        ax.barh(yi, v, height=0.62, color=c, alpha=0.85)
        ax.errorbar(v, yi, xerr=se, color=INK, capsize=2, lw=0.8)
        ax.text(101, yi, f"{v:.1f} ± {se:.1f}%", va="center", fontsize=7, color=INK)
        ax.text(119, yi, f"{n25}/60", va="center", ha="left", fontsize=7, color=MUTED)
    ax.axvline(93.4, color=TEACHER, ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.text(101, y[0] + 0.75, "every gate", fontsize=7, color=MUTED, va="bottom")
    ax.text(119, y[0] + 0.75, "runs all 25", fontsize=7, color=MUTED, va="bottom")
    ax.set_xlim(0, 132)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("agents through every gate, 60 held-out courses [%] (± standard error)")
    ax.grid(axis="y", visible=False)
    save(fig, "test")


def fig_per_gate():
    """Share through each gate on the held-out courses: the small network falls off at later gates."""
    test = {**scores(MODELS / "eval_full_test.txt"), **scores(MODELS / "eval_rl_test.txt")}
    series = [("teacher", [99, 97, 96, 96, 95], TEACHER, "o", "--"),
              ("small, round 5", [96, 96, 95, 89, 78], SMALL, "o", ":"),
              ("small, round 7", test["models/motionnet_more_dagger2.pt"]["gates"], SMALL, "o", "-"),
              ("large, round 2", test["models/motionnet_big_dagger2.pt"]["gates"], LARGE, "s", "-"),
              ("+ PPO, iteration 30", test["models/motionnet_big_rl.pt"]["gates"], RL, "^", "-")]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.55, 2.4))
    for name, g, c, m, ls in series:
        ax.plot(range(1, 6), g, marker=m, ls=ls, color=c, label=name)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("gate")
    ax.set_ylabel("agents through [%]")
    ax.set_ylim(75, 100)
    ax.legend(loc="lower left", ncol=1)
    save(fig, "per_gate")


def fig_rl_validation():
    """Checkpoints on the validation courses, paired against the start."""
    runs = [("PPO", scores(MODELS / "eval_rl_val.txt"), "models/motionnet_big_rl_it{}.pt", RL, "o", -0.4),
            ("PPO + miss penalty", scores(MODELS / "eval_rlmiss_val.txt"), "models/motionnet_big_rlmiss_it{}.pt",
             MISS, "s", 0.4)]
    its = list(range(3, 31, 3))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    for name, sc, pattern, c, m, dx in runs:
        d = [sc[pattern.format(i)]["diff"] for i in its]
        se = [sc[pattern.format(i)]["diff_se"] for i in its]
        ax.errorbar(np.array(its) + dx, d, se, fmt=m + "-", color=c, capsize=2, label=name)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(95.3 - 91.1, color=TEACHER, ls="--", lw=0.8)
    ax.text(30.8, 95.3 - 91.1 + 0.2, "teacher", ha="right", va="bottom", fontsize=7, color=TEACHER)
    ax.set_xticks(its)
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("vs start [percentage points]")
    ax.legend(loc="lower right")
    save(fig, "rl_validation")


def fig_rl_training():
    """Training-course curves of the two PPO runs (same courses per iteration)."""
    a, b = rl_log(MODELS / "rl_full_big.log"), rl_log(MODELS / "rl_full_big_miss.log")
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.2))

    def smooth(x, k=5):
        return np.convolve(x, np.ones(k) / k, mode="valid")

    for log, name, c in ((a, "PPO", RL), (b, "PPO + miss penalty", MISS)):
        axs[0].plot(log["it"], log["every"], color=c, alpha=0.3, lw=0.8)
        axs[0].plot(log["it"][2:-2], smooth(log["every"]), color=c, label=name)
        axs[1].plot(log["it"], log["gates"], color=c, alpha=0.3, lw=0.8)
        axs[1].plot(log["it"][2:-2], smooth(log["gates"]), color=c, label=name)
        ok = np.isfinite(log["kl"])
        axs[2].plot(log["it"][ok], log["kl"][ok], "o-", color=c, ms=2.5, lw=1, label=name)
    axs[0].set_title("(a) through every gate [%]", loc="left")
    axs[1].set_title("(b) gates passed [%]", loc="left")
    axs[2].set_title("(c) KL per update", loc="left")
    axs[2].axhline(0.02, color=MUTED, ls="--", lw=0.8)
    axs[2].text(30, 0.0185, "early-stop target", ha="right", va="top", fontsize=7, color=MUTED)
    axs[2].set_ylim(0, 0.022)
    for ax in axs:
        ax.set_xlabel("iteration")
        ax.set_xticks([1, 10, 20, 30])
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=1.2)
    save(fig, "rl_training")


if __name__ == "__main__":
    fig_dagger()
    fig_test()
    fig_per_gate()
    fig_rl_validation()
    fig_rl_training()
    fig_camera()
