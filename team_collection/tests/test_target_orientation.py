"""Loaded robots turn toward the station and return forward; search uses the policy."""
import unittest

import mujoco
import numpy as np

from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection


class TargetOrientationTest(unittest.TestCase):
    def make_env(self, loaded=True):
        env = MultiBottleCollection(num_agents=1, num_bottles=1, seed=0)
        self.addCleanup(env.close)
        env.reset(seed=0)
        sensor = env.robot_sensors['agrobot_0']
        env.data.qpos[sensor.qpos_indices] = [1, 0]
        env.data.qpos[env._mv_qpos_yaw_addr[0]] = 0
        env.data.mocap_pos[env.bottle_mocap_ids[0]] = [1.4, .17, env.bottle_heights[0]]
        mujoco.mj_forward(env.model, env.data)
        if loaded:
            self.assertEqual(env.evaluate_env_state()[3]['pickups'], {'agrobot_0': 0})
        return env

    def test_loaded_robot_turns_before_driving_forward_without_teleporting(self):
        env = self.make_env()
        for yaw in (0, np.pi / 4, np.pi / 2, np.pi):
            with self.subTest(yaw=yaw):
                env.data.qpos[env._mv_qpos_yaw_addr[0]] = yaw
                mujoco.mj_forward(env.model, env.data)
                env.step_agent('agrobot_0', [-1, -1])
                before = env.data.qpos.copy()
                env.step_move_all()
                np.testing.assert_array_equal(env.data.qpos, before)
                velocity = env.data.ctrl[env.velocity_actuators[0, :2]]
                if yaw != np.pi:
                    np.testing.assert_array_equal(velocity, 0)
                    self.assertGreater(env.data.ctrl[env.velocity_actuators[0, 2]], 0)
                else:
                    self.assertLess(velocity[0], 0)  # Facing the station: forward in world -X.
                    self.assertAlmostEqual(env.data.ctrl[env.velocity_actuators[0, 2]], 0)

    def test_loaded_robot_completes_delivery_even_with_reverse_actions(self):
        env = self.make_env()
        for _ in range(120):
            _, _, done, _, _ = env.step_all({'agrobot_0': [-1, -1]})
            yaw = env.data.qpos[env._mv_qpos_yaw_addr[0]]
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            velocity = env.data.ctrl[env.velocity_actuators[0, :2]]
            self.assertGreaterEqual(float(velocity @ forward), -1e-9)
            if done:
                break
        self.assertTrue(done)
        self.assertTrue(env.delivered[0])

    def test_empty_robot_keeps_policy_translation_and_rotation(self):
        env = self.make_env(loaded=False)
        env.step_agent('agrobot_0', [-1, -1])
        before = env.data.qpos.copy()
        env.step_move_all()
        np.testing.assert_array_equal(env.data.qpos, before)
        self.assertLess(env.data.ctrl[env.velocity_actuators[0, 0]], 0)
        self.assertLess(env.data.ctrl[env.velocity_actuators[0, 2]], 0)


if __name__ == '__main__':
    unittest.main()
