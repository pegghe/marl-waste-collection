"""Real compound contacts, inertia, actuator motion and stable full-size spawn."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

import mujoco
import numpy as np

from masb3_experiments.envs.multibottle_push_ray_v0 import MultiBottlePushRay


class PhysicsTest(unittest.TestCase):
    def make_env(self, **kwargs):
        env = MultiBottlePushRay(seed=0, **kwargs)
        self.addCleanup(env.close)
        env.reset(seed=0)
        return env

    def place(self, env, robots, bottles):
        for body, pose in zip(env.robot_mujoco_body_ids.values(), robots):
            addr = env.model.jnt_qposadr[env.model.body_jntadr[body]]
            env.data.qpos[addr:addr + 3] = pose
        for body, pose in zip(env.mujoco_bottle_ids, bottles):
            addr = env.bottle_qpos_addrs[body]
            env.data.qpos[addr:addr + 3] = pose
        env.data.qvel[:] = 0
        env.data.ctrl[:] = 0
        mujoco.mj_forward(env.model, env.data)
        for body in env.mujoco_bottle_ids:
            env.bottle_previous_distances[body] = env.distance_xy(body, env.target_id)

    def test_visible_primitives_are_massive_colliders_with_no_mocap_or_old_boxes(self):
        env = self.make_env()
        self.assertEqual(env.model.nmocap, 0)
        for name, body in env.robot_mujoco_body_ids.items():
            self.assertAlmostEqual(env.model.body_mass[body], 1)
            self.assertTrue(np.all(env.model.body_inertia[body] > 0))
            ids = env.robot_geom_ids[name]
            self.assertGreater(len(ids), 20)
            self.assertTrue(np.all(env.model.geom_contype[ids] == 1))
            self.assertTrue(np.all(env.model.geom_rgba[ids, 3] == 1))
            self.assertTrue(np.all(env.ray_geom_types[ids] == 4))
        for body in env.mujoco_bottle_ids:
            self.assertAlmostEqual(env.model.body_mass[body], .05)
            ids = env.bottle_geom_ids[body]
            self.assertEqual(len(ids), 5)
            self.assertTrue(np.all(env.model.geom_contype[ids] == 1))
            self.assertTrue(np.all(env.ray_geom_types[ids] == 0))
            self.assertNotIn(mujoco.mjtGeom.mjGEOM_BOX, env.model.geom_type[ids])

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
            poses += [(env.data.xpos[body, :2], env.bottle_radii[body]) for body in env.mujoco_bottle_ids]
            for i, (xy, radius) in enumerate(poses):
                self.assertLessEqual(np.linalg.norm(xy) + radius, env.spawn_radius + 1e-10)
                for other, other_radius in poses[:i]:
                    self.assertGreaterEqual(np.linalg.norm(xy - other), radius + other_radius + env.spawn_clearance)
            self.assertFalse(env._contact_pairs())
            qpos = env.data.qpos.copy()
            env.reset(seed=seed)
            np.testing.assert_array_equal(qpos, env.data.qpos)

    def test_real_leg_contact_moves_bottle_and_earns_push_reward_beyond_old_ten_cm_gate(self):
        env = self.make_env(num_agents=1)
        self.place(env, [[-2, 0, 0]], [[-1, .17, 0]])
        robot = env.robot_mujoco_body_ids['agrobot_0']
        bottle = env.mujoco_bottle_ids[0]
        touched = False
        max_reward = -np.inf
        max_bottle_x = -1
        with redirect_stdout(StringIO()):
            for _ in range(100):
                _, rewards, done, _, _ = env.step_all({'agrobot_0': np.array([1, 0])})
                if tuple(sorted((robot, bottle))) in env._contact_pairs():
                    touched = True
                    self.assertGreater(env.distance_xy(robot, bottle), .1)
                    max_reward = max(max_reward, rewards['agrobot_0'])
                if not done:
                    max_bottle_x = max(max_bottle_x, env.data.xpos[bottle, 0])
                self.assertTrue(np.isfinite(env.data.qpos).all())
                self.assertGreater(min((c.dist for c in env.data.contact), default=0), -.02)
                if done:
                    break
        self.assertTrue(touched)
        self.assertGreater(max_reward, 0)
        self.assertGreater(max_bottle_x, -.95)

    def test_robot_collisions_block_interpenetration(self):
        env = self.make_env()
        self.place(env, [[-1.2, 0, 0], [0, 0, 0]], [[-2.5, 2.5, 0]])
        pair = tuple(sorted(env.robot_mujoco_body_ids.values()))
        touched = False
        for _ in range(60):
            env.step_all({'agrobot_0': np.array([1, 0]), 'agrobot_1': np.zeros(2)})
            touched |= pair in env._contact_pairs()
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
