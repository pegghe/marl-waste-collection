"""Checks for the locally copied pushing baseline."""
import unittest
import mujoco
import numpy as np
from masb3_experiments.envs.multibottle_push_ray_v0 import MultiBottlePushRay


class MultiBottleTest(unittest.TestCase):
    def make_env(self):
        env = MultiBottlePushRay(num_agents=2, num_bottles=2, nrays=9, seed=0)
        self.addCleanup(env.close)
        return env

    def test_reset_and_shared_physics(self):
        env = self.make_env()
        observations, _ = env.reset(seed=3)
        self.assertEqual(len(observations), 2)
        for name, obs in observations.items():
            self.assertEqual(obs.shape, (76,))
            self.assertTrue(np.isfinite(obs).all())
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(env.agents[name].observation_space.contains(obs))
        before = env.data.time
        _, rewards, _, _, _ = env.step_all({name: np.zeros(2) for name in env.agents})
        self.assertAlmostEqual(env.data.time - before, env.dt * env.sim_steps_per_decission)
        self.assertEqual(set(rewards), set(env.agents))

    def test_bottles_spawn_without_overlap(self):
        env = self.make_env()
        env.reset(seed=7)
        a, b = env.mujoco_bottle_ids
        radii = [env.bottle_radii[body] for body in env.mujoco_bottle_ids]
        self.assertGreaterEqual(np.linalg.norm(env.data.xpos[a, :2] - env.data.xpos[b, :2]), sum(radii) + env.spawn_clearance)

    def test_delivery_removes_all_bottles_and_reset_restores_them(self):
        env = self.make_env()
        env.reset(seed=0)
        for body in env.mujoco_bottle_ids:
            addr = env.bottle_qpos_addrs[body]
            env.data.qpos[addr:addr + 2] = env.data.xpos[env.target_id, :2]
        mujoco.mj_forward(env.model, env.data)
        _, terminated, _, _ = env.evaluate_env_state()
        self.assertTrue(terminated)
        self.assertEqual(env.pending_bottle_ids, [])
        env.reset(seed=0)
        self.assertEqual(len(env.pending_bottle_ids), 2)


if __name__ == '__main__':
    unittest.main()
