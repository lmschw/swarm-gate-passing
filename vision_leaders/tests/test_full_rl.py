import argparse

import numpy as np
import torch

from vision_leaders import full_rl as rl
from vision_leaders.full import MotionNet, make_camera, model_params
from vision_leaders.options import add_gate_options


def _params():
    p = argparse.ArgumentParser()
    p.add_argument("--lone-post-aim", default="centre")
    add_gate_options(p)
    return model_params(p.parse_args(["--sense-range", "6", "--sticky-targets"]))


def test_advantages_match_discounted_returns_with_lambda_one():
    rewards = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)
    values = np.array([[0.5], [0.2], [0.1], [9.0]], dtype=np.float32)
    adv, ret = rl.advantages(rewards, values, terminal=True, gamma=0.9, lam=1.0)
    np.testing.assert_allclose(ret[:, 0], [0.9, 1.0, 0.0], atol=1e-6)     # terminal: the bootstrap 9 is ignored
    np.testing.assert_allclose(adv, ret - values[:-1], atol=1e-6)
    _, ret = rl.advantages(rewards, values, terminal=False, gamma=0.9, lam=1.0)
    np.testing.assert_allclose(ret[2, 0], 0.9 * 9.0, atol=1e-5)


def test_episode_records_one_row_per_decision_and_its_update_runs():
    torch.manual_seed(0)
    params = _params()
    net = MotionNet(channels=(4, 4, 4), hidden=8)
    log_std = torch.nn.Parameter(torch.log(torch.tensor([0.5, 0.25])))
    ep = rl.episode(3, params, net, log_std.detach(), duration=2.0, decide_every=5)
    T, n = ep["rewards"].shape
    assert (T, n) == (8, 25) and ep["terminal"]        # the miss penalty makes the end final
    assert ep["images"].shape[:2] == (T, n) and ep["images"].dtype == np.uint8
    assert ep["feats"].shape == (T + 1, n, rl.N_FEATURES) and np.isfinite(ep["feats"]).all()
    assert ep["actions"].shape == (T, n, 2) and ep["labels"].shape == (T, n, 2)

    critic = rl.Critic()
    batch = rl.flatten([ep], critic, gamma=0.99, lam=0.95)
    assert len(batch["adv"]) == T * n
    opt_pi = torch.optim.Adam([*net.parameters(), log_std], lr=1e-3)
    opt_v = torch.optim.Adam(critic.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in net.parameters()]
    stats = rl.update(net, log_std, critic, batch, opt_pi, opt_v, train_policy=True, epochs=1, minibatch=64,
                      gen=torch.Generator().manual_seed(0))
    assert np.isfinite([stats["value"], stats["policy"], stats["bc"]]).all()
    assert any((a != b).any() for a, b in zip(before, net.parameters()))


def test_gates_left_open_cost_the_miss_penalty_at_the_end():
    params = _params()
    net = MotionNet(channels=(4, 4, 4), hidden=8)
    log_std = torch.log(torch.tensor([0.5, 0.25]))
    ep = rl.episode(3, params, net, log_std, duration=1.0, decide_every=5, miss_penalty=0.5)
    assert ep["terminal"]                                        # the end is final, not bootstrapped
    np.testing.assert_allclose(ep["rewards"][:-1], 0.0)
    np.testing.assert_allclose(ep["rewards"][-1], -0.5 * 5)      # 1 s in, all five gates still open
    ep = rl.episode(3, params, net, log_std, duration=1.0, decide_every=5, miss_penalty=0.0)
    assert not ep["terminal"] and (ep["rewards"] == 0).all()


def test_team_reward_adds_the_swarms_mean():
    params = _params()
    net = MotionNet(channels=(4, 4, 4), hidden=8)
    log_std = torch.log(torch.tensor([0.5, 0.25]))
    ep = rl.episode(3, params, net, log_std, duration=1.0, decide_every=5, miss_penalty=0.5, team_reward=1.0)
    np.testing.assert_allclose(ep["rewards"][-1], -0.5 * 5 * 2)  # its own -2.5 plus the swarm's mean -2.5


def test_a_narrow_camera_network_is_fine_tuned_on_its_own_images_with_the_camera_teachers_labels():
    torch.manual_seed(0)
    params = _params()
    net = MotionNet(make_camera(45), hidden=16)
    log_std = torch.log(torch.tensor([0.5, 0.5]))
    ep = rl.episode(3, params, net, log_std, duration=1.0, decide_every=5, teacher="camera")
    assert ep["images"].shape[-1] == 18
    full = rl.episode(3, params, net, log_std, duration=1.0, decide_every=5)
    assert not np.allclose(ep["labels"], full["labels"])
