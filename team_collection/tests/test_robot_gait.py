"""Visible walking at low speeds, isolated from physics and observations."""
import unittest

import mujoco
import numpy as np

from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection


class RobotGaitTest(unittest.TestCase):
    def setUp(self):
        self.env = MultiBottleCollection(num_agents=2, num_bottles=1, seed=0)
        self.addCleanup(self.env.close)
        self.env.reset(seed=0)

    def test_low_speed_walk_is_visible_then_fades_out_and_resets(self):
        env = self.env
        # Walk at only 4 cm/s: the old 0.35 m/s blend barely moved the feet.
        for _ in range(20):
            env.data.qpos[0] += .04 * env.dt
            env.robot_gait.update(env.dt)
        self.assertGreater(env.robot_gait.gait_blend[0], .95)
        self.assertGreater(env.robot_gait.gait_phase[0], np.pi / 2)
        self.assertEqual(env.robot_gait.gait_blend[1], 0)
        phase = env.robot_gait.gait_phase.copy()
        for _ in range(30):
            env.robot_gait.update(env.dt)
        self.assertLess(env.robot_gait.gait_blend[0], .001)
        np.testing.assert_array_equal(env.robot_gait.gait_phase, phase)
        env.reset(seed=1)
        np.testing.assert_array_equal(env.robot_gait.gait_phase, 0)
        np.testing.assert_array_equal(env.robot_gait.gait_blend, 0)

    def test_foot_swing_is_large_and_soles_stay_above_ground(self):
        env = self.env
        env.robot_gait.gait_blend[:] = 1
        positions = []
        for phase in np.linspace(0, 2 * np.pi, 25):
            env.robot_gait.gait_phase[:] = phase
            with env.robot_gait.pose():
                feet = env.robot_gait.geom_ids[:, :, -1]
                for foot in feet.ravel():
                    frame = env.data.geom_xmat[foot].reshape(3, 3)
                    bottom = env.data.geom_xpos[foot, 2] - np.linalg.norm(frame[2] * env.model.geom_size[foot])
                    self.assertGreaterEqual(bottom, -1e-10)
                foot = feet[0, 0]
                body = env.robot_gait.body_ids[0]
                frame = env.data.xmat[body].reshape(3, 3)
                positions.append((env.data.geom_xpos[foot] - env.data.xpos[body]) @ frame)
        positions = np.array(positions)
        self.assertGreater(np.ptp(positions[:, 0]), .15)
        self.assertGreater(np.ptp(positions[:, 2]), .05)

    def test_turning_in_place_also_steps_the_legs(self):
        env = self.env
        position = env.data.qpos[env.robot_gait.qpos_indices].copy()
        for _ in range(20):
            env.data.qpos[env.robot_gait.yaw_indices[0]] += .4 * env.dt
            env.robot_gait.update(env.dt)
        np.testing.assert_array_equal(env.data.qpos[env.robot_gait.qpos_indices], position)
        self.assertGreater(env.robot_gait.gait_blend[0], .95)
        self.assertGreater(env.robot_gait.gait_phase[0], np.pi / 2)
        self.assertEqual(env.robot_gait.gait_blend[1], 0)

    def test_render_restores_geometry_observations_and_physics_even_on_error(self):
        env = self.env
        observations = env.get_observations()
        env.robot_gait.gait_phase[:] = .7
        env.robot_gait.gait_blend[:] = .8
        data_names = ('qpos', 'qvel', 'ctrl', 'xpos', 'xmat', 'geom_xpos', 'geom_xmat')
        data_before = {key: getattr(env.data, key).copy() for key in data_names}
        model_names = ('geom_pos', 'geom_quat', 'geom_rgba', 'geom_contype', 'geom_size',
                       'body_mass', 'body_inertia')
        model_before = {key: getattr(env.model, key).copy() for key in model_names}
        contacts = env.data.ncon
        for fail in (False, True):
            try:
                with env.robot_gait.pose():
                    self.assertFalse(np.array_equal(env.data.geom_xpos, data_before['geom_xpos']))
                    if fail:
                        raise RuntimeError('interrupted render')
            except RuntimeError:
                pass
            for key, expected in data_before.items():
                np.testing.assert_array_equal(getattr(env.data, key), expected)
            for key, expected in model_before.items():
                np.testing.assert_array_equal(getattr(env.model, key), expected)
            self.assertEqual(env.data.ncon, contacts)
            for name, expected in observations.items():
                np.testing.assert_array_equal(env.get_observation(name), expected)


if __name__ == '__main__':
    unittest.main()
