"""Head sensing geometry, semantic layout, legacy parity and memory reset."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection
from masb3_experiments.envs import raycast


class LegacySensorsTest(unittest.TestCase):
    def setUp(self):
        self.env = MultiBottleCollection(num_agents=2, num_bottles=1, seed=0)
        self.addCleanup(self.env.close)
        self.env.reset(seed=0)
        self.sensor = self.env.robot_sensors['agrobot_0']
        self.place()

    def place(self, bottle=(-3, -3), peer=(-3, 3), yaw=0):
        e = self.env
        for name, robot in e.robot_mujoco_body_ids.items():
            addr = e.model.jnt_qposadr[e.model.body_jntadr[robot]]
            e.data.qpos[addr:addr + 3] = [0, 0, yaw] if name == 'agrobot_0' else [*peer, 0]
        e.data.mocap_pos[e.bottle_mocap_ids[0]] = [*bottle, e.bottle_heights[0]]
        e.data.mocap_quat[e.bottle_mocap_ids[0]] = [1, 0, 0, 0]
        e.data.qvel[:] = 0
        mujoco.mj_forward(e.model, e.data)
        return e.get_observation('agrobot_0')

    def test_empty_space_has_legacy_none_encoding_and_excludes_self_and_floor(self):
        obs = self.place()
        rays = obs[-63:].reshape(9, 7)
        np.testing.assert_array_equal(rays[:, 0], 1)
        np.testing.assert_array_equal(rays[:, 1:6], 0)
        np.testing.assert_array_equal(rays[:, 6], 1)
        self.assertTrue(self.env.agents['agrobot_0'].observation_space.contains(obs))
        self.assertEqual(obs.shape, (67,))

    def test_arena_boundaries_are_obstacles_in_all_four_directions(self):
        e = self.env
        body = e.robot_mujoco_body_ids['agrobot_0']
        addr = e.model.jnt_qposadr[e.model.body_jntadr[body]]
        for xy, yaw, side in [
            ((3, 0), 0, 'east'), ((-3, 0), np.pi, 'west'),
            ((0, 3), np.pi / 2, 'north'), ((0, -3), -np.pi / 2, 'south'),
        ]:
            with self.subTest(side=side):
                self.place()
                e.data.qpos[addr:addr + 3] = [*xy, yaw]
                mujoco.mj_forward(e.model, e.data)
                obs = e.get_observation('agrobot_0')
                wall = e.model.geom(f'boundary_{side}').id
                self.assertEqual(self.sensor.ray_geomids[4], wall)
                self.assertAlmostEqual(self.sensor.ray_distances[4], .65, places=5)
                rays = obs[-63:].reshape(9, 7)
                self.assertEqual(rays[4, 4], 1)  # obstacle category
                self.assertAlmostEqual(float(rays[4, 0]), .65 / 2, places=5)
                self.assertTrue(e.agents['agrobot_0'].observation_space.contains(obs))
                # The sensor stays inside the perimeter even at the joint limit.
                e.data.qpos[addr:addr + 2] = np.asarray(xy) * (3.5 / 3)
                mujoco.mj_forward(e.model, e.data)
                self.sensor.update()
                self.assertEqual(self.sensor.ray_geomids[4], wall)
                self.assertAlmostEqual(self.sensor.ray_distances[4], .15, places=5)

    def test_nine_horizontal_unit_directions_at_bottle_mid_height(self):
        self.place(yaw=0)
        origin = self.sensor.raycaster.raycast_origins_buf[self.sensor.body_id]
        np.testing.assert_allclose(origin, [0.350001, 0, 0.09])
        directions = self.sensor.raycaster.raycast_ray_dirs_buf[self.sensor.body_id]
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
        np.testing.assert_allclose(np.rad2deg(np.arctan2(directions[:, 1], directions[:, 0])),
                                   np.linspace(-60, 60, 9), atol=1e-12)
        np.testing.assert_allclose(np.rad2deg(np.arcsin(-directions[:, 2])),
                                   [0] * 9, atol=1e-12)
        self.place(yaw=np.pi / 2)
        np.testing.assert_allclose(self.sensor.raycaster.raycast_origins_buf[self.sensor.body_id],
                                   [0, 0.350001, 0.09], atol=1e-12)

    def test_rays_detect_the_same_geometries_used_for_collision(self):
        obs = self.place(bottle=(1, 0))
        self.assertIn(0, self.sensor.ray_types)
        self.assertTrue(np.all(self.sensor.ray_distances[self.sensor.ray_distances >= 0] <= 2))
        hits = self.sensor.ray_geomids[self.sensor.ray_geomids >= 0]
        self.assertTrue(np.all(self.env.model.geom_contype[hits] == 8))
        self.assertTrue(set(hits).issubset(set(self.env.bottle_geom_ids[self.env.mujoco_bottle_ids[0]])))
        ids, distances = self.env.perform_raycast(self.sensor.body_id)
        np.testing.assert_array_equal(ids, self.sensor.ray_geomids)
        np.testing.assert_array_equal(distances, self.sensor.ray_distances)
        self.place(peer=(1.3, -.185))
        self.assertIn(4, self.sensor.ray_types)
        hits = self.sensor.ray_geomids[self.sensor.ray_geomids >= 0]
        self.assertTrue(set(hits).issubset(set(self.env.robot_geom_ids['agrobot_1'])))
        groups = self.env.model.geom_group[self.sensor.geom_ids].copy()
        self.env.get_observation('agrobot_0')
        np.testing.assert_array_equal(groups, self.env.model.geom_group[self.sensor.geom_ids])

    def test_two_metre_limit(self):
        self.place(bottle=(1, 0))
        self.env.data.mocap_pos[self.env.bottle_mocap_ids[0], :2] = [3.5, 0]
        mujoco.mj_forward(self.env.model, self.env.data)
        obs = self.env.get_observation('agrobot_0')
        self.assertTrue(np.all(self.sensor.ray_geomids == -1))

    def test_every_ray_can_detect_bottles_and_robot_geometry(self):
        for index, angle in enumerate(np.deg2rad(np.linspace(-60, 60, 9))):
            point = np.array([.35, 0]) + np.array([np.cos(angle), np.sin(angle)])
            with self.subTest(ray=index, target='bottle'):
                self.place(bottle=point)
                self.assertEqual(self.sensor.ray_types[index], 0)
            with self.subTest(ray=index, target='robot'):
                # Aim through a leg at the shared sensing height.
                self.place(peer=point - np.array([.1425, .185]))
                self.assertEqual(self.sensor.ray_types[index], 4)

    def test_ray_features_keep_the_legacy_encoding(self):
        self.place(bottle=(1, 0))
        legacy = Path(__file__).resolve().parents[2] / 'legacy_collection' / 'agents.py'
        spec = importlib.util.spec_from_file_location('reference_legacy_agents', legacy)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'raycast': raycast}):
            spec.loader.exec_module(module)
        sensor = self.sensor
        reference = SimpleNamespace(ray_count=9, ray_categories=sensor.categories, ray_length=2,
                                    ray_distances=sensor.ray_distances, ray_types=sensor.ray_types)
        np.testing.assert_array_equal(sensor.get_ray_observation(),
                                      module.RobotAgent.get_ray_observation(reference))

    def test_incompatible_sensor_configuration_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'nrays=9'):
            MultiBottleCollection(nrays=10)


if __name__ == '__main__':
    unittest.main()
