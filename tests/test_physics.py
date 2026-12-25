"""The randomised physics must act like real physics, not just change the
model's numbers: a sliding block should stop after about v^2 / (2 * mu * g),
whatever its mass."""
import mujoco
import numpy as np
import pytest

from envs.fetch import make_env

SPEED = 0.5  # m/s


def setup_env(**physics):
    env = make_env("FetchPush", physics)
    env.reset(seed=0)
    u = env.unwrapped
    joint = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_JOINT, "object0:joint")
    return env, u.model, u.data, u.model.jnt_qposadr[joint], u.model.jnt_dofadr[joint]


def slide_distance(**physics):
    _, m, d, q, v = setup_env(**physics)
    d.qpos[q:q + 2] = [1.30, 0.50]   # clear part of the table
    d.mocap_pos[0][2] += 0.2         # gripper out of the way
    for _ in range(400):
        mujoco.mj_step(m, d)
    d.qvel[v:v + 6] = 0
    d.qvel[v + 1] = SPEED
    start = d.qpos[q + 1]
    for _ in range(1000):
        mujoco.mj_step(m, d)
    return d.qpos[q + 1] - start


@pytest.mark.parametrize("scale", [0.3, 1.0, 3.0])
def test_inertia_follows_mass(scale):
    """The mass matrix MuJoCo really uses must match the scaled mass."""
    env, m, d, _, v = setup_env(mass_scale=scale)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full, d.qM)
    assert m.body_mass[env._obj] == pytest.approx(2.0 * scale)
    assert np.diag(full)[v:v + 3] == pytest.approx(2.0 * scale)


@pytest.mark.parametrize("scale", [0.3, 1.0, 3.0])
def test_slide_distance_does_not_depend_on_mass(scale):
    assert slide_distance(mass_scale=scale) == pytest.approx(SPEED ** 2 / (2 * 9.81), rel=0.15)


# Only below friction x1: above that a cube tips instead of sliding.
@pytest.mark.parametrize("scale", [0.3, 0.7])
def test_slide_distance_follows_friction(scale):
    expected = SPEED ** 2 / (2 * 9.81 * scale)
    assert slide_distance(friction_scale=scale) == pytest.approx(expected, rel=0.15)


def test_mass_is_updated_on_every_reset():
    env, m, d, _, v = setup_env(mass_scale=[0.5, 2.0])
    for seed in range(5):
        env.reset(seed=seed)
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, full, d.qM)
        assert full[v, v] == pytest.approx(2.0 * env.current["mass_scale"])
