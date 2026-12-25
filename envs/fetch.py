"""Fetch robot-arm environments with optional physics randomization.

PhysicsRandomizer changes the simulated physics at every reset:
  - mass_scale:     multiplies the object's mass and inertia
  - friction_scale: multiplies the sliding friction of every geom
                    (MuJoCo combines two contacting geoms with max(), so
                    scaling only the object would often do nothing)
  - action_noise:   std of Gaussian noise added to every action
  - obs_noise:      std of Gaussian noise added to the observation vector

Each setting is either a number (fixed, used for testing) or a [low, high]
list (sampled uniformly at every reset, used for training).
"""
import re

import gymnasium as gym
import numpy as np

# Test conditions. All of them lie OUTSIDE the training ranges in
# configs/push_dr_*.yaml, so they are physics the agents have never seen.
TEST_CONDITIONS = {
    "default": {},
    "heavy_3x": {"mass_scale": 3.0},
    "light_0.3x": {"mass_scale": 0.3},
    "slippery_0.3x": {"friction_scale": 0.3},
    "grippy_2x": {"friction_scale": 2.0},
    "noisy": {"action_noise": 0.1, "obs_noise": 0.01},
    "combined": {"mass_scale": 2.5, "friction_scale": 0.4,
                 "action_noise": 0.1, "obs_noise": 0.01},
}

DEFAULT_PHYSICS = {"mass_scale": 1.0, "friction_scale": 1.0,
                   "action_noise": 0.0, "obs_noise": 0.0}


def _register():
    import gymnasium_robotics
    gym.register_envs(gymnasium_robotics)


def resolve_env_id(name):
    """'FetchPush' -> newest registered version, e.g. 'FetchPush-v4'.
    A full id such as 'FetchPush-v4' is returned unchanged."""
    _register()
    if re.search(r"-v\d+$", name):
        return name
    pattern = re.compile(rf"^{re.escape(name)}-v(\d+)$")
    versions = [int(m.group(1)) for env_id in gym.registry
                if (m := pattern.match(env_id))]
    if not versions:
        raise ValueError(f"No registered environment named {name}")
    return f"{name}-v{max(versions)}"


class PhysicsRandomizer(gym.Wrapper):
    def __init__(self, env, physics=None, object_body="object0"):
        super().__init__(env)
        import mujoco

        self.physics = {**DEFAULT_PHYSICS, **(physics or {})}
        self._model = env.unwrapped.model
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, object_body)
        self._obj = body_id if body_id >= 0 else None  # FetchReach has no object
        self._mass0 = self._model.body_mass.copy()
        self._inertia0 = self._model.body_inertia.copy()
        self._friction0 = self._model.geom_friction.copy()
        self._scratch = mujoco.MjData(self._model)  # only used by mj_setConst
        self._rng = np.random.default_rng()
        self.current = dict(DEFAULT_PHYSICS)

    def _sample(self, value):
        if isinstance(value, (list, tuple)):
            low, high = value
            return float(self._rng.uniform(low, high))
        return float(value)

    def _apply(self, mass_scale, friction_scale):
        import mujoco

        m = self._model
        if self._obj is not None:
            m.body_mass[self._obj] = self._mass0[self._obj] * mass_scale
            m.body_inertia[self._obj] = self._inertia0[self._obj] * mass_scale
            # MuJoCo precomputes the object's inertia (dof_M0). Without this
            # refresh the weight changes but the block keeps its old inertia.
            mujoco.mj_setConst(m, self._scratch)
        m.geom_friction[:, 0] = self._friction0[:, 0] * friction_scale

    def _noisy_obs(self, obs):
        std = self.current["obs_noise"]
        if std > 0:
            obs = dict(obs)
            noise = self._rng.normal(0.0, std, size=obs["observation"].shape)
            obs["observation"] = (obs["observation"] + noise).astype(obs["observation"].dtype)
        return obs

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed + 1_000_003)
        self.current = {k: self._sample(v) for k, v in self.physics.items()}
        self._apply(self.current["mass_scale"], self.current["friction_scale"])
        obs, info = self.env.reset(seed=seed, options=options)
        info = dict(info, physics=dict(self.current))
        return self._noisy_obs(obs), info

    def step(self, action):
        std = self.current["action_noise"]
        if std > 0:
            action = action + self._rng.normal(0.0, std, size=np.shape(action))
            action = np.clip(action, self.action_space.low, self.action_space.high)
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy_obs(obs), reward, terminated, truncated, info


def _fix_fetch_reset(env):
    """Work around a reset bug in gymnasium-robotics 1.3.x (MuJoCo Fetch envs).

    Its _reset_sim calls mj_resetData and never restores the robot's initial
    joint positions or the mocap target set up at construction, so after every
    reset() the robot base sits at the origin and the gripper starts at about
    (1.435, 0.264, 0.786) instead of initial_gripper_xpos (1.342, 0.749, 0.535),
    while goals are still sampled around initial_gripper_xpos. 1.2.x restored
    time/qpos/qvel instead. This puts that restore back (plus the mocap target)
    and keeps the upstream object placement unchanged."""
    import mujoco
    from gymnasium_robotics.envs.fetch.fetch_env import MujocoFetchEnv

    u = env.unwrapped
    if not isinstance(u, MujocoFetchEnv):
        return
    init_mocap_pos = u.data.mocap_pos.copy()    # state right after _env_setup
    init_mocap_quat = u.data.mocap_quat.copy()

    def _reset_sim():
        mujoco.mj_resetData(u.model, u.data)
        u.data.time = u.initial_time
        u.data.qpos[:] = u.initial_qpos
        u.data.qvel[:] = u.initial_qvel
        u.data.mocap_pos[:] = init_mocap_pos
        u.data.mocap_quat[:] = init_mocap_quat
        # Object placement: same code as gymnasium-robotics 1.3.1.
        if u.has_object:
            object_xpos = u.initial_gripper_xpos[:2]
            while np.linalg.norm(object_xpos - u.initial_gripper_xpos[:2]) < 0.1:
                object_xpos = u.initial_gripper_xpos[:2] + u.np_random.uniform(
                    -u.obj_range, u.obj_range, size=2)
            object_qpos = u._utils.get_joint_qpos(u.model, u.data, "object0:joint")
            assert object_qpos.shape == (7,)
            object_qpos[:2] = object_xpos
            u._utils.set_joint_qpos(u.model, u.data, "object0:joint", object_qpos)
        mujoco.mj_forward(u.model, u.data)
        return True

    u._reset_sim = _reset_sim


def make_env(env_name, physics=None, render_mode=None):
    """Build a Fetch env. physics=None gives default physics with no wrapper
    effects (the wrapper is still added so every env behaves the same)."""
    env = gym.make(resolve_env_id(env_name), render_mode=render_mode)
    _fix_fetch_reset(env)
    return PhysicsRandomizer(env, physics)


def episode_length(env):
    spec = env.spec
    if spec is not None and spec.max_episode_steps:
        return int(spec.max_episode_steps)
    return 50


def make_reward_fn(env):
    """Sparse Fetch reward, vectorised: 0 if within threshold, else -1."""
    threshold = float(env.unwrapped.distance_threshold)

    def reward_fn(achieved_goal, goal):
        dist = np.linalg.norm(achieved_goal - goal, axis=-1)
        return -(dist > threshold).astype(np.float32)

    return reward_fn
