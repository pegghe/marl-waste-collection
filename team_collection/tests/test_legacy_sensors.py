"""Head sensing geometry, semantic layout, legacy parity and memory reset."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from masb3_experiments.envs.multibottle_push_ray_v0 import MultiBottlePushRay
from masb3_experiments.envs import raycast


class LegacySensorsTest(unittest.TestCase):
    def setUp(self):
        self.env = MultiBottlePushRay(num_agents=2, num_bottles=1, seed=0)
        self.addCleanup(self.env.close)
        self.env.reset(seed=0)
        self.sensor = self.env.robot_sensors['agrobot_0']
        self.place()

    def place(self, bottle=(-3, -3), peer=(-3, 3), yaw=0):
        e = self.env
        for name, robot in e.robot_mujoco_body_ids.items():
            addr = e.model.jnt_qposadr[e.model.body_jntadr[robot]]
            e.data.qpos[addr:addr + 3] = [0, 0, yaw] if name == 'agrobot_0' else [*peer, 0]
        addr = e.bottle_qpos_addrs[e.mujoco_bottle_ids[0]]
        e.data.qpos[addr:addr + 3] = [*bottle, 0]
        e.data.qvel[:] = 0
        mujoco.mj_forward(e.model, e.data)
        self.sensor.detected_type = -1
        return e.get_observation('agrobot_0')

    def test_empty_space_has_legacy_none_encoding_and_excludes_self_and_floor(self):
        obs = self.place()
        rays = obs[13:].reshape(9, 7)
        np.testing.assert_array_equal(rays[:, 0], 1)
        np.testing.assert_array_equal(rays[:, 1:6], 0)
        np.testing.assert_array_equal(rays[:, 6], 1)
        self.assertTrue(self.env.agents['agrobot_0'].observation_space.contains(obs))
        np.testing.assert_array_equal(obs[7:10], [1, 0, 0])
        np.testing.assert_array_equal(obs[10:13], 0)
        self.assertEqual(obs[6], 1)
        np.testing.assert_array_equal(obs[4:6], self.env.data.xpos[self.env.target_id, :2])

    def test_nine_unit_directions_and_sensor_pose_match_legacy(self):
        self.place(yaw=0)
        origin = self.sensor.raycaster.raycast_origins_buf[self.sensor.body_id]
        np.testing.assert_allclose(origin, [0.350001, 0, self.env.robot_heights['agrobot_0'] + 0.19])
        directions = self.sensor.raycaster.raycast_ray_dirs_buf[self.sensor.body_id]
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
        np.testing.assert_allclose(np.rad2deg(np.arctan2(directions[:, 1], directions[:, 0])),
                                   [-60, 0, 60] * 3, atol=1e-12)
        np.testing.assert_allclose(np.rad2deg(np.arcsin(-directions[:, 2])),
                                   [0] * 3 + [15] * 3 + [30] * 3, atol=1e-12)
        self.place(yaw=np.pi / 2)
        np.testing.assert_allclose(self.sensor.raycaster.raycast_origins_buf[self.sensor.body_id],
                                   [0, 0.350001, self.env.robot_heights['agrobot_0'] + 0.19], atol=1e-12)

    def test_rays_detect_the_same_geometries_used_for_collision(self):
        obs = self.place(bottle=(1, 0))
        self.assertIn(0, self.sensor.ray_types)
        np.testing.assert_array_equal(obs[10:13], [1, 0, 0])
        self.assertTrue(np.all(self.sensor.ray_distances[self.sensor.ray_distances >= 0] <= 2))
        hits = self.sensor.ray_geomids[self.sensor.ray_geomids >= 0]
        self.assertTrue(np.all(self.env.model.geom_contype[hits] == 1))
        self.assertTrue(set(hits).issubset(set(self.env.bottle_geom_ids[self.env.mujoco_bottle_ids[0]])))
        ids, distances = self.env.perform_raycast(self.sensor.body_id)
        np.testing.assert_array_equal(ids, self.sensor.ray_geomids)
        np.testing.assert_array_equal(distances, self.sensor.ray_distances)
        self.place(peer=(1.3, 0))
        self.assertIn(4, self.sensor.ray_types)
        hits = self.sensor.ray_geomids[self.sensor.ray_geomids >= 0]
        self.assertTrue(set(hits).issubset(set(self.env.robot_geom_ids['agrobot_1'])))
        groups = self.env.model.geom_group[self.sensor.geom_ids].copy()
        self.env.get_observation('agrobot_0')
        np.testing.assert_array_equal(groups, self.env.model.geom_group[self.sensor.geom_ids])

    def test_two_metre_limit_and_material_memory(self):
        self.place(bottle=(1, 0))
        self.assertEqual(self.sensor.detected_type, 0)
        addr = self.env.bottle_qpos_addrs[self.env.mujoco_bottle_ids[0]]
        self.env.data.qpos[addr:addr + 2] = [3.5, 0]
        mujoco.mj_forward(self.env.model, self.env.data)
        obs = self.env.get_observation('agrobot_0')
        self.assertTrue(np.all(self.sensor.ray_geomids == -1))
        np.testing.assert_array_equal(obs[10:13], [1, 0, 0])
        with patch.object(self.sensor, 'update'):
            self.env.reset(seed=7)
        self.assertEqual(self.sensor.detected_type, -1)

    def test_observation_matches_legacy_implementation_for_identical_inputs(self):
        obs = self.place(bottle=(1, 0))
        legacy = Path(__file__).resolve().parents[2] / 'legacy_collection' / 'agents.py'
        spec = importlib.util.spec_from_file_location('reference_legacy_agents', legacy)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'raycast': raycast}):
            spec.loader.exec_module(module)
        sensor = self.sensor
        reference = SimpleNamespace(
            env=SimpleNamespace(drone_active=False, sorting=True,
                                target=self.env.data.xpos[self.env.target_id, :2], shared_comm=np.zeros(4)),
            position=self.env.data.qpos[sensor.qpos_indices],
            velocity=self.env.data.qvel[sensor.qvel_indices], go=1,
            specialization=0, detected_type=sensor.detected_type, material_count=3,
            ray_count=9, ray_categories=sensor.categories, ray_length=2,
            ray_distances=sensor.ray_distances, ray_types=sensor.ray_types)
        reference.get_ray_observation = lambda: module.RobotAgent.get_ray_observation(reference)
        np.testing.assert_array_equal(obs, module.RobotAgent.get_observation(reference))

    def test_incompatible_sensor_configuration_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'nrays=9'):
            MultiBottlePushRay(nrays=10)


if __name__ == '__main__':
    unittest.main()
