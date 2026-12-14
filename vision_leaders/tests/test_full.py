import numpy as np
import torch

from emergent_leaders import GateMotion, ModelParams
from vision_leaders.courses import course, start
from vision_leaders.full import CAMERA, FullSimulation, MotionNet, make_camera, rollout, score


def _params():
    return ModelParams(sigma_leader=0.7, lone_post_aim="centre", local_alignment=True, goal_gain=6.0)


def test_motion_net_outputs_bounded_speed_and_round_trips(tmp_path):
    torch.manual_seed(0)
    net = MotionNet(CAMERA, u_max=0.1, w_scale=0.2, hidden=32).eval()
    images = np.random.default_rng(0).integers(0, 255, (5, 3, CAMERA.height, CAMERA.width), dtype=np.uint8)
    u, w = net.predict(images)
    assert u.shape == w.shape == (5,) and ((u >= 0) & (u <= 0.1)).all()
    net.save(tmp_path / "m.pt")
    back = MotionNet.load(tmp_path / "m.pt")
    assert back.cam.agent_ring and back.config == net.config
    np.testing.assert_allclose(back.predict(images)[1], w, rtol=1e-5)


class _Constant:
    cam = CAMERA

    def __init__(self, u, w):
        self.u, self.w, self.calls = u, w, 0

    def predict(self, images):
        self.calls += 1
        n = len(images)
        return np.full(n, self.u), np.full(n, self.w)


def test_network_commands_drive_every_agent_and_are_held_between_decisions():
    p = _params()
    net = _Constant(0.05, 0.2)
    sim = FullSimulation(params=p, state=start(100), gates=course("winding", 5, 100, 7.0, params=p), explore=False,
                         check_course=False, net=net, decide_every=5)
    heading = sim.state.heading.copy()
    for _ in range(10):
        sim.step()
    assert net.calls == 2
    turned = (sim.state.heading - heading + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(turned, 10 * 0.2 * p.dt, atol=1e-9)
    # the rule's commands stay available as labels
    u, w = sim.rule_commands()
    assert u.shape == (25,) and not np.allclose(w, 0.2)


def test_rollout_labels_every_agent_with_the_rules_commands():
    images, u, w = rollout(0, _params(), duration=5.0, every=20)
    assert images.shape == (5 * 25, 3, CAMERA.height, CAMERA.width) and u.shape == w.shape == (125,)
    assert (images[:, 2] == 128).any()   # ring-coloured agents (blue 0.5) are in view


def test_moving_gates_move_what_the_camera_shows():
    params = _params()
    gates = course("winding", 5, 0, 7.0, params=params)
    moving = GateMotion(amplitude=2.0, period=40.0, phases=(np.pi / 2,) * 5)   # at the far end at t = 0
    sims = [FullSimulation(params=params, state=start(0), gates=gates, explore=False, seed=0, check_course=False,
                           gate_motion=m) for m in (None, moving)]
    assert sims[0].gates == tuple(gates) and sims[1].gates == moving.at(gates, 0.0) != tuple(gates)
    assert sims[1].course == tuple(gates)
    assert not np.array_equal(sims[0].observe(), sims[1].observe())


def test_a_narrower_camera_is_a_crop_of_the_wide_one_and_agents_can_look_plain_or_carry_a_face():
    params = _params()
    gates = course("winding", 5, 100, 7.0, params=params)
    images = {}
    for fov, agents in ((180, "ring"), (90, "ring"), (45, "ring"), (180, "plain"), (180, "face")):
        cam = make_camera(fov, agents)
        sim = FullSimulation(params=params, state=start(100), gates=gates, explore=False, check_course=False,
                             camera=cam)
        images[fov, agents] = sim.observe()
        assert images[fov, agents].shape == (25, 3, 16, round(72 * fov / 180))
    wide = images[180, "ring"]
    np.testing.assert_array_equal(images[90, "ring"], wide[..., 18:54])
    np.testing.assert_array_equal(images[45, "ring"], wide[..., 27:45])
    assert make_camera() == CAMERA
    # no ring: agents only in grey; with a face, grey and dark agents, and the posts are drawn the same
    grey = lambda im: (im == 217).all(axis=1).any()   # noqa: E731   (a pixel filled by a plain agent)
    dark = lambda im: (im == 26).all(axis=1).any()    # noqa: E731   (a pixel filled by a face)
    assert grey(images[180, "plain"]) and not dark(images[180, "plain"]) and not grey(wide)
    assert grey(images[180, "face"]) and dark(images[180, "face"])
    net = MotionNet(make_camera(45, "face"), hidden=16)
    assert net.predict(images[45, "ring"])[0].shape == (25,)


def test_the_camera_teacher_senses_only_what_lies_in_the_field_of_view():
    params = _params()
    gates = course("winding", 5, 100, 7.0, params=params)

    def sim(fov, teacher):
        return FullSimulation(params=params, state=start(100), gates=gates, explore=False, check_course=False,
                              camera=make_camera(fov), teacher=teacher)

    full, wide, narrow = sim(45, "full"), sim(180, "camera"), sim(45, "camera")
    dist_full, bearing = full._geometry()
    dist_narrow = narrow._geometry()[0]
    in_view = np.abs(bearing) <= np.radians(22.5)
    np.testing.assert_array_equal(np.isfinite(dist_narrow), np.isfinite(dist_full) & in_view)
    assert np.isfinite(dist_full).sum() > np.isfinite(wide._geometry()[0]).sum() > np.isfinite(dist_narrow).sum()
    # gate leaders: only agents with a post of their target gate in view
    s = narrow.state
    for i in np.flatnonzero(s.gate_target >= 0):
        assert narrow._in_view(np.asarray(gates[s.gate_target[i]].posts))[i].any()
    assert (narrow.state.gate_target >= 0).sum() <= (full.state.gate_target >= 0).sum()
    u_full, w_full = full.rule_commands()
    u_narrow, w_narrow = narrow.rule_commands()
    assert not np.allclose(w_full, w_narrow)
    passed, every = score("rule-fov90", 100, params)
    assert passed.shape == (5,) and 0.0 <= every <= 1.0
