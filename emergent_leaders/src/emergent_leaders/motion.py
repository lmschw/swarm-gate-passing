"""Motion model: virtual-force flocking on unicycle agents.

Each agent i has position x_i and heading theta_i. Every term of the virtual
force is expressed in agent i's body frame (x forward, y left):

    f_i = alpha * p_i + beta * h_i + goal_gain * gamma_i * g_i

    p_i   proximal control: sum over sensed neighbours j of
          F(d_ij) * [cos(phi_ij), sin(phi_ij)],
          F(d) = -epsilon * (2 sigma_i^4 / d^5 - sigma_i^2 / d^3)
          (attractive for d > sqrt(2) sigma_i, repulsive below)
    h_i   heading alignment: the (unnormalised) sum of the heading vectors of
          i and its sensed neighbours (or of all agents, if
          local_alignment is off), rotated into i's frame
    g_i   goal direction: unit vector towards the goal heading psi_i
    gamma_i  1 for leaders, 0 for followers (or any weight, if goal_weight is given)

The force is mapped to speed commands and integrated with forward Euler:

    u_i = clip(k1 * f_x + u_c, 0, u_max)
    w_i = clip(k2 * f_y, -w_max, w_max)
    x_i += u_i [cos theta_i, sin theta_i] dt,   theta_i += w_i dt
"""
import numpy as np


def wrap_to_pi(angle):
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def neighbour_geometry(pos, heading, sense_range):
    """Pairwise distances and body-frame bearings.

    dist[i, j] is inf for j == i and for j outside i's sensing range, so that
    every force term vanishes for unsensed pairs. bearing[i, j] is the angle
    of j as seen from i, relative to theta_i, wrapped to [-pi, pi).
    """
    diff = pos[None, :, :] - pos[:, None, :]          # diff[i, j] = x_j - x_i
    dist = np.hypot(diff[..., 0], diff[..., 1])
    dist[(dist > sense_range) | (dist == 0.0)] = np.inf
    bearing = wrap_to_pi(np.arctan2(diff[..., 1], diff[..., 0]) - heading[:, None])
    return dist, bearing


def proximal_control(dist, bearing, sigma, epsilon, attraction=None):
    """sigma: per-agent spacing parameter, shape (n,). attraction: optional
    factor on the attractive part of the force (0 keeps only the repulsion),
    per agent, shape (n,), or per pair, shape (n, n) (row i: agent i's
    attraction to each neighbour)."""
    s = sigma[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        magnitude = -epsilon * (2.0 * s**4 / dist**5 - s**2 / dist**3)
    magnitude[~np.isfinite(dist)] = 0.0
    if attraction is not None:
        attraction = np.asarray(attraction)
        factor = attraction if attraction.ndim == 2 else attraction[:, None]
        magnitude = np.where(magnitude > 0, factor * magnitude, magnitude)
    return np.sum(magnitude * np.cos(bearing), axis=1), np.sum(magnitude * np.sin(bearing), axis=1)


def heading_alignment(heading, sensed=None):
    """sensed: (n, n) bool mask of the agents each agent aligns with (itself is
    always included); None aligns every agent with the whole swarm."""
    if sensed is None:
        total = np.sum(np.exp(1j * heading))
    else:
        total = (sensed | np.eye(len(heading), dtype=bool)) @ np.exp(1j * heading)
    local = total * np.exp(-1j * heading)
    return local.real, local.imag


def goal_attraction(heading, goal_heading):
    rel = goal_heading - heading
    return np.cos(rel), np.sin(rel)


def virtual_force(pos, heading, is_leader, goal_heading, params, geometry=None, goal_weight=None, sigma=None,
                  align_with=None, attraction=None):
    """Returns (f_x, f_y) in each agent's body frame. goal_weight, if given,
    replaces gamma_i (leaders 1, followers 0) as the weight of the goal term;
    sigma, if given, replaces the spacing parameters (sigma_leader for
    leaders, sigma for followers); align_with, if given, is the (n, n) bool
    mask of the agents each agent aligns with and replaces the
    local_alignment rule; attraction, if given, scales each agent's
    attraction to its neighbours (see proximal_control)."""
    dist, bearing = geometry if geometry is not None else neighbour_geometry(pos, heading, params.sense_range)
    if sigma is None:
        sigma = np.where(is_leader, params.sigma_leader, params.sigma)
    p_x, p_y = proximal_control(dist, bearing, sigma, params.epsilon, attraction)
    if align_with is None and params.local_alignment:
        align_with = np.isfinite(dist)
    h_x, h_y = heading_alignment(heading, align_with)
    g_x, g_y = goal_attraction(heading, goal_heading)
    gamma = is_leader.astype(float) if goal_weight is None else goal_weight
    f_x = params.alpha * p_x + params.beta * h_x + params.goal_gain * gamma * g_x
    f_y = params.alpha * p_y + params.beta * h_y + params.goal_gain * gamma * g_y
    return f_x, f_y


def post_avoidance(pos, heading, posts, params, sensed=None):
    """Body-frame (f_x, f_y) pushing each agent away from posts (m, 2): the
    repulsive half of the proximal force, -epsilon (2 s^4 / d^5 - s^2 / d^3)
    for d < sqrt(2) s with s = post_avoid_sigma and d the distance from the
    post's edge, weighted post_avoid_weight * alpha. sensed: optional (n, m)
    bool, the posts each agent reacts to (default all)."""
    s = params.post_avoid_sigma
    diff = posts[None, :, :] - pos[:, None, :]
    d = np.maximum(np.hypot(diff[..., 0], diff[..., 1]) - params.post_radius, 0.02)
    magnitude = np.minimum(-params.epsilon * (2.0 * s**4 / d**5 - s**2 / d**3), 0.0)
    if sensed is not None:
        magnitude = np.where(sensed, magnitude, 0.0)
    bearing = wrap_to_pi(np.arctan2(diff[..., 1], diff[..., 0]) - heading[:, None])
    k = params.post_avoid_weight * params.alpha
    return k * np.sum(magnitude * np.cos(bearing), axis=1), k * np.sum(magnitude * np.sin(bearing), axis=1)


def velocity_commands(f_x, f_y, params):
    u = np.clip(params.k1 * f_x + params.u_c, 0.0, params.u_max)
    w = np.clip(params.k2 * f_y, -params.w_max, params.w_max)
    return u, w


def integrate(pos, heading, u, w, dt):
    step = (u * dt)[:, None] * np.column_stack([np.cos(heading), np.sin(heading)])
    return pos + step, wrap_to_pi(heading + w * dt)
