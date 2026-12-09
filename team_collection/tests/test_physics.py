"""Real compound contacts, inertia, actuator motion and stable full-size spawn."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

import mujoco
import numpy as np

from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection


def contact_pairs(env):
    owners = env.model.body_rootid[env.model.geom_bodyid]
    return {tuple(sorted((int(owners[c.geom1]), int(owners[c.geom2]))))
            for c in env.data.contact if c.efc_address >= 0}


class PhysicsTest(unittest.TestCase):
    def make_env(self, **kwargs):
        env = MultiBottleCollection(seed=0, **kwargs)
        self.addCleanup(env.close)
        env.reset(seed=0)
        return env

    def place(self, env, robots, bottles):
        for body, pose in zip(env.robot_mujoco_body_ids.values(), robots):
            addr = env.model.jnt_qposadr[env.model.body_jntadr[body]]
            env.data.qpos[addr:addr + 3] = pose
        for index, pose in enumerate(bottles):
            env.data.mocap_pos[env.bottle_mocap_ids[index]] = [*pose[:2], env.bottle_heights[index]]
        env.data.qvel[:] = 0
        env.data.ctrl[:] = 0
        mujoco.mj_forward(env.model, env.data)

    def test_robot_collisions_and_fixed_bottle_share_the_visible_primitives(self):
        env = self.make_env()
        self.assertEqual(env.model.nmocap, env.num_bottles)
        for name, body in env.robot_mujoco_body_ids.items():
            self.assertAlmostEqual(env.model.body_mass[body], 1)
            self.assertTrue(np.all(env.model.body_inertia[body] > 0))
            ids = env.robot_geom_ids[name]
            self.assertGreater(len(ids), 20)
            self.assertTrue(np.all(np.isin(env.model.geom_contype[ids], [1, 4])))
            self.assertTrue(np.all(env.model.geom_rgba[ids, 3] == 1))
            self.assertTrue(np.all(env.ray_geom_types[ids] == 4))
        for body in env.mujoco_bottle_ids:
            self.assertAlmostEqual(env.model.body_mass[body], .05)
            ids = env.bottle_geom_ids[body]
            self.assertEqual(len(ids), 5)
            self.assertTrue(np.all(env.model.geom_contype[ids] == 8))
            self.assertTrue(np.all(env.ray_geom_types[ids] == 0))
            self.assertNotIn(mujoco.mjtGeom.mjGEOM_BOX, env.model.geom_type[ids])

    def test_legs_ignore_bottles_after_reset(self):
        env = self.make_env(num_agents=1)
        for _ in range(2):
            robot = env.robot_geom_ids[env.robot_names[0]]
            bottles = env.bottle_geom_ids[env.mujoco_bottle_ids[0]]
            legs = robot[env.model.geom_contype[robot] == 4]
            self.assertEqual(len(legs), 20)
            for geom in robot:
                for bottle in bottles:
                    collides = bool(
                        (env.model.geom_contype[geom] & env.model.geom_conaffinity[bottle])
                        or (env.model.geom_contype[bottle] & env.model.geom_conaffinity[geom])
                    )
                    self.assertEqual(collides, geom not in legs)
            env.model.geom_contype[bottles] = 0
            env.model.geom_conaffinity[bottles] = 0
            env.reset(seed=0)

    def test_cardboard_has_box_geometry_and_its_robots_are_blue(self):
        env = self.make_env(num_agents=4, num_bottles=4,
                            robot_types=[1, 0, 1, 0], waste_types=[0, 1, 0, 1])
        for seed in (0, 1):
            env.reset(seed=seed)
            for robot, material in enumerate(env.robot_types):
                color = [.10, .35, .95, 1] if material == 1 else [.96, .70, .04, 1]
                for part in ('torso', 'head', 'front_left_upper', 'rear_right_upper'):
                    np.testing.assert_allclose(env.model.geom(f'visual_{robot}_dog_{part}').rgba, color)
            for waste, body in enumerate(env.mujoco_bottle_ids):
                ids = env.bottle_geom_ids[body]
                self.assertAlmostEqual(env.model.body_mass[body], env.bottle_mass)
                self.assertTrue(np.all(env.model.geom_contype[ids] == 8))
                self.assertTrue(np.all(env.model.geom_conaffinity[ids] == 9))
                self.assertTrue(np.all(env.ray_geom_types[ids] == env.waste_types[waste]))
                if env.waste_types[waste] == 1:
                    self.assertTrue(np.all(env.model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_BOX))
                else:
                    self.assertNotIn(mujoco.mjtGeom.mjGEOM_BOX, env.model.geom_type[ids])

    def test_legs_ignore_other_robot_legs_but_collide_with_body(self):
        env = self.make_env(num_agents=2)
        first, second = [env.robot_geom_ids[name] for name in env.robot_names]
        legs = first[env.model.geom_contype[first] == 4]
        self.assertEqual(len(legs), 20)
        for leg in legs:
            for other in second:
                collides = bool(
                    (env.model.geom_contype[leg] & env.model.geom_conaffinity[other])
                    or (env.model.geom_contype[other] & env.model.geom_conaffinity[leg])
                )
                self.assertEqual(collides, env.model.geom_contype[other] != 4)

    def test_mass_changes_scale_compound_inertia(self):
        a = self.make_env()
        b = self.make_env(robot_mass=2, bottle_mass=.1)
        for name in ['robot_0', 'bottle_0']:
            np.testing.assert_allclose(b.model.body(name).mass, 2 * a.model.body(name).mass)
            np.testing.assert_allclose(b.model.body(name).inertia, 2 * a.model.body(name).inertia)

    def test_default_team_spawns_clear_and_repeats_with_seed(self):
        env = self.make_env(num_agents=16, num_bottles=4)
        for seed in range(3):
            obs, _ = env.reset(seed=seed)
            poses = [(env.data.xpos[body, :2], env.robot_radii[name])
                     for name, body in env.robot_mujoco_body_ids.items()]
            poses += [(env.data.xpos[body, :2], env.bottle_radii[index]) for index, body in enumerate(env.mujoco_bottle_ids)]
            for i, (xy, radius) in enumerate(poses):
                self.assertLessEqual(np.linalg.norm(xy) + radius, env.spawn_radius + 1e-10)
                for other, other_radius in poses[:i]:
                    self.assertGreaterEqual(np.linalg.norm(xy - other), radius + other_radius + env.spawn_clearance)
            self.assertFalse(contact_pairs(env))
            qpos = env.data.qpos.copy()
            env.reset(seed=seed)
            np.testing.assert_array_equal(qpos, env.data.qpos)

    def test_robot_collisions_block_interpenetration(self):
        env = self.make_env()
        self.place(env, [[-1.2, 0, 0], [0, 0, 0]], [[-2.5, 2.5, 0]])
        pair = tuple(sorted(env.robot_mujoco_body_ids.values()))
        touched = False
        for _ in range(60):
            env.step_all({'agrobot_0': np.array([1, 0]), 'agrobot_1': np.zeros(2)})
            touched |= pair in contact_pairs(env)
            self.assertTrue(np.isfinite(env.data.qpos).all())
        self.assertTrue(touched)
        self.assertGreater(env.distance_xy(*env.robot_mujoco_body_ids.values()), .4)
        self.assertGreater(min((c.dist for c in env.data.contact), default=0), -.02)

    def test_turning_uses_actuators_without_teleporting_the_heading(self):
        env = self.make_env(num_agents=1)
        self.place(env, [[-2, 0, 0]], [[2, 0, 0]])
        env.step_agent('agrobot_0', [0, 1])
        before = env.data.qpos.copy()
        env.step_move_all()
        np.testing.assert_array_equal(before, env.data.qpos)
        self.assertGreater(env.data.ctrl[env.velocity_actuators[0, 2]], 0)
        env.do_simulation(env.data.ctrl, env.frame_skip)
        self.assertGreater(env.data.qpos[2], 0)


if __name__ == '__main__':
    unittest.main()
