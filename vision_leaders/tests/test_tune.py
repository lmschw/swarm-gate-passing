import math

import numpy as np
import pytest
import torch

from vision_leaders.camera import CameraParams
from vision_leaders.network import GoalNet
from vision_leaders.tune import Controller, LastLayer, Tuned, apply_last_layer, from_settings, to_settings

CAM = CameraParams()


def _net():
    torch.manual_seed(0)
    return GoalNet(CAM, near=True).eval()


def _images(n=16):
    return np.random.default_rng(0).integers(0, 255, (n, 3, CAM.height, CAM.width), dtype=np.uint8)


def _turn(a, b):
    return np.degrees(np.angle(np.exp(1j * (a - b))))


def test_default_settings_change_nothing():
    net, x = _net(), _images()
    p0, b0, n0 = net.predict(x)
    p1, b1, n1 = Tuned(net).predict(x)
    np.testing.assert_allclose(p1, p0, rtol=1e-5)
    np.testing.assert_allclose(_turn(b1, b0), 0, atol=1e-4)
    np.testing.assert_allclose(n1, n0, rtol=1e-5)
    p2, b2, n2 = apply_last_layer(net, LastLayer()).predict(x)
    np.testing.assert_allclose(p2, p0, rtol=1e-5)
    np.testing.assert_allclose(_turn(b2, b0), 0, atol=1e-4)
    np.testing.assert_allclose(n2, n0, rtol=1e-5)


def test_controller_thresholds_and_bearing():
    net, x = _net(), _images()
    p0, b0, n0 = net.predict(x)
    c = Controller(lead_threshold=float(np.median(p0)), near_threshold=0.3, bearing_offset=10.0, bearing_scale=1.0)
    p, b, n = Tuned(net, c).predict(x)
    assert ((p >= 0.5) == (p0 >= c.lead_threshold)).all()
    assert ((n >= 0.5) == (n0 >= 0.3)).all()
    np.testing.assert_allclose(_turn(b, b0), 10.0, atol=1e-3)


def test_last_layer_rotation_turns_every_bearing():
    net, x = _net(), _images()
    p0, b0, _ = net.predict(x)
    p, b, _ = apply_last_layer(net, LastLayer(rotation=-10.0)).predict(x)
    np.testing.assert_allclose(_turn(b, b0), -10.0, atol=1e-3)
    np.testing.assert_allclose(p, p0, rtol=1e-5)


@pytest.mark.parametrize("kind, settings", [("controller", Controller(0.3, 0.6, 6.0, -5.0, 1.2)),
                                            ("weights", LastLayer(1.0, -1.0, 1.5, 0.8, 5.0, 0.1, -0.1))])
def test_settings_round_trip(kind, settings):
    back = to_settings(from_settings(settings, kind), kind)
    for a, b in zip(vars(back).values(), vars(settings).values()):
        assert a == pytest.approx(b)


def test_fixed_settings_keep_their_base_values():
    base = Controller(goal_gain=6.0)
    x = from_settings(Controller(0.3, 0.6, 6.0, -5.0, 1.2), "controller", fixed=["goal_gain"])
    assert len(x) == 4
    back = to_settings(x, "controller", base=base, fixed=["goal_gain"])
    assert back == Controller(0.3, 0.6, 6.0, -5.0, 1.2)
    assert to_settings(np.ones(4), "controller", base=base, fixed=["goal_gain"]).goal_gain == 6.0


def test_controller_without_a_gain_keeps_the_params_gain():
    from emergent_leaders import ModelParams
    params = ModelParams(goal_gain=6.0)
    assert Tuned(_net()).model_params(params).goal_gain == 6.0
    assert Tuned(_net(), Controller(goal_gain=8.0)).model_params(params).goal_gain == 8.0


@pytest.mark.parametrize("argv, aim, gain", [([], False, 6.0), (["--goal-gain", "4"], False, 4.0),
                                             ([], True, None), (["--goal-gain", "5"], True, 5.0)])
def test_gate_goal_gain(argv, aim, gain):
    import argparse
    from vision_leaders.options import add_gate_options, gate_overrides
    parser = argparse.ArgumentParser()
    parser.add_argument("--aim", default=None)
    add_gate_options(parser)
    args = parser.parse_args(argv + (["--aim", "x.json"] if aim else []))
    assert gate_overrides(args).get("goal_gain") == gain
