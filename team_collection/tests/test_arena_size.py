"""Arena dimensions scale geometry, joint limits and spawn without changing observations."""
import unittest
import mujoco
import numpy as np
from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection


class ArenaSizeTest(unittest.TestCase):
    def test_larger_arena_scales_limits_spawn_and_rays(self):
        env = MultiBottleCollection(num_agents=2, num_bottles=4, arena_size=14, seed=0)
        self.addCleanup(env.close)
        for seed in range(3):
            obs, _ = env.reset(seed=seed)
            for name, sensor in env.robot_sensors.items():
                self.assertEqual(obs[name].shape, (70,))
                self.assertTrue(env.agents[name].observation_space.contains(obs[name]))
                position = env.data.qpos[sensor.qpos_indices]
                self.assertLessEqual(np.linalg.norm(position) + env.robot_radii[name], 5.25 + 1e-9)
                joints = env.model.dof_jntid[sensor.qvel_indices]
                np.testing.assert_allclose(env.model.jnt_range[joints], [[-6.5, 6.5]] * 2)
            for body in env.mujoco_bottle_ids:
                distance = np.linalg.norm(env.data.xpos[body, :2])
                self.assertGreaterEqual(distance, 5.25)
                self.assertLessEqual(distance, 6.125)
        np.testing.assert_allclose(env.model.geom('floor').size[:2], [7, 7])
        sensor = env.robot_sensors[env.robot_names[0]]
        yaw_addr = env.model.jnt_qposadr[env.model.joint('robot_0_yaw').id]
        for xy, yaw, side in [((6.5, 0), 0, 'east'), ((-6.5, 0), np.pi, 'west'),
                              ((0, 6.5), np.pi / 2, 'north'), ((0, -6.5), -np.pi / 2, 'south')]:
            env.data.qpos[sensor.qpos_indices] = xy
            env.data.qpos[yaw_addr] = yaw
            mujoco.mj_forward(env.model, env.data)
            sensor.update()
            self.assertEqual(sensor.ray_geomids[4], env.model.geom(f'boundary_{side}').id)
            self.assertAlmostEqual(sensor.ray_distances[4], .15, places=5)
            self.assertEqual(sensor.ray_types[4], 3)

    def test_invalid_arena_sizes(self):
        for size in (0, -14, 7, float('nan'), float('inf')):
            with self.subTest(size=size), self.assertRaises(ValueError):
                MultiBottleCollection(arena_size=size)
