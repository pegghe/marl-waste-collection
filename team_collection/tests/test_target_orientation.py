"""Automatic steering switches from available bottles to the station."""
import unittest

import mujoco
import numpy as np

from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection


class TargetOrientationTest(unittest.TestCase):
    def test_reverse_action_cannot_drive_away_from_station(self):
        env = MultiBottleCollection(num_agents=1, num_bottles=1, seed=0)
        self.addCleanup(env.close)
        env.reset(seed=0)
        sensor = env.robot_sensors['agrobot_0']
        env.data.qpos[sensor.qpos_indices] = [1, 0]
        env.loads[0] = 0
        env.carriers[0] = 0
        for yaw in (0, np.pi / 4, np.pi / 2, np.pi):
            env.data.qpos[env._mv_qpos_yaw_addr[0]] = yaw
            mujoco.mj_forward(env.model, env.data)
            env.step_agent('agrobot_0', [-1, 0])
            env.step_move_all()
            velocity = env.data.ctrl[env.velocity_actuators[0, :2]]
            target_delta = env.data.xpos[env.target_id, :2] - env.data.xpos[sensor.body_id, :2]
            self.assertGreaterEqual(float(velocity @ target_delta), -1e-12)
            if yaw == 0:
                np.testing.assert_array_equal(velocity, 0)
            if yaw == np.pi:
                self.assertLess(velocity[0], 0)

    def test_target_switch_and_unavailable_bottles(self):
        env = MultiBottleCollection(num_agents=1, num_bottles=2, seed=0)
        self.addCleanup(env.close)
        env.reset(seed=0)
        addr = env._mv_qpos_yaw_addr[0]
        sensor = env.robot_sensors['agrobot_0']
        env.data.qpos[sensor.qpos_indices] = [1, 1]
        env.data.qpos[addr] = 0
        env.data.mocap_pos[env.bottle_mocap_ids, :2] = [[1, 2], [1, -2]]
        mujoco.mj_forward(env.model, env.data)

        def steering():
            env.step_agent('agrobot_0', [0, -1])
            before = env.data.qpos.copy()
            env.step_move_all()
            np.testing.assert_array_equal(env.data.qpos, before)
            return env.data.ctrl[env.velocity_actuators[0, 2]]

        self.assertGreater(steering(), 0)  # Nearest bottle is above.
        env.carriers[0] = 0
        env.loads[0] = 0
        self.assertLess(steering(), 0)  # Station is below and left.
        env.loads[0] = -1
        self.assertLess(steering(), 0)  # Carried bottle is excluded.
        env.delivered[1] = True
        self.assertEqual(steering(), 0)  # No available target.


if __name__ == '__main__':
    unittest.main()
