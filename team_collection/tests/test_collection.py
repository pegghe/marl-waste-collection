"""Capacity-one collection rules and a fixed observation schema for later teams."""
import unittest

import mujoco
import numpy as np

from masb3 import TimeLimitMAEnv
from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection


class CollectionTest(unittest.TestCase):
    def make_env(self, agents=1, bottles=1, **kwargs):
        env = MultiBottleCollection(num_agents=agents, num_bottles=bottles, seed=0, **kwargs)
        self.addCleanup(env.close)
        env.reset(seed=0)
        return env

    def place(self, env, robots, bottles):
        for body, pose in zip(env.robot_mujoco_body_ids.values(), robots):
            addr = env.model.jnt_qposadr[env.model.body_jntadr[body]]
            env.data.qpos[addr:addr + 3] = pose
        for index, xy in enumerate(bottles):
            env.data.mocap_pos[env.bottle_mocap_ids[index]] = [*xy, env.bottle_heights[index]]
            env.data.mocap_quat[env.bottle_mocap_ids[index]] = [1, 0, 0, 0]
        env.data.qvel[:] = 0
        env.data.ctrl[:] = 0
        mujoco.mj_forward(env.model, env.data)
        env.previous_robot_positions[:] = env.data.xpos[env._mv_robot_ids, :2]

    def tick(self, env):
        return env.step_all({name: np.zeros(2) for name in env.agents})

    def test_robot_contacts_penalize_both_once_and_stop_after_separation(self):
        env = self.make_env(agents=3)
        self.place(env, [[0, 0, 0], [0, .15, 0], [-2, -2, 0]], [[2.5, 2.5]])
        _, _, _, info = env.evaluate_env_state()
        self.assertEqual(info['robot_contact_penalties'], {
            'agrobot_0': .05, 'agrobot_1': .05, 'agrobot_2': 0.0,
        })
        rewards, _, _, _ = env.evaluate_env_state()
        self.assertAlmostEqual(rewards['agrobot_0'], -env.time_penalty - env.robot_contact_penalty)
        self.assertAlmostEqual(rewards['agrobot_1'], -env.time_penalty - env.robot_contact_penalty)
        self.assertAlmostEqual(rewards['agrobot_2'], -env.time_penalty)
        self.place(env, [[0, 0, 0], [0, 2, 0], [-2, -2, 0]], [[2.5, 2.5]])
        self.assertEqual(env._robot_contact_penalties(), dict.fromkeys(env.agents, 0.0))

    def test_bottle_contact_does_not_trigger_robot_contact_penalty(self):
        env = self.make_env()
        self.place(env, [[0, 0, 0]], [[.175, .185]])
        self.assertGreater(env.data.ncon, 0)
        self.assertEqual(env._robot_contact_penalties(), {'agrobot_0': 0.0})

    def test_counts_and_observation_size_do_not_depend_on_curriculum(self):
        for agents, bottles in [(1, 1), (2, 4)]:
            env = self.make_env(agents, bottles)
            observations = env.get_observations()
            self.assertEqual(len(observations), agents)
            self.assertEqual(len(env.mujoco_bottle_ids), bottles)
            for name, obs in observations.items():
                self.assertEqual(obs.shape, (70,))
                self.assertEqual(obs.dtype, np.float32)
                self.assertTrue(env.agents[name].observation_space.contains(obs))
                self.assertEqual(obs[2], bottles)
                self.assertEqual(obs[3], 0)
                np.testing.assert_array_equal(obs[4:7], [1, 0, 0])
                np.testing.assert_array_equal(obs[7:], env.robot_sensors[name].get_ray_observation().ravel())

    def test_material_one_hot_counts_and_ray_categories(self):
        env = self.make_env(agents=3, bottles=4, robot_types=[0, 1, 2], waste_types=[0, 1, 1, 2])
        self.place(env, [[-2, -2, 0], [0, -2, 0], [2, -2, 0]],
                   [[-1, -2], [1, -2], [2, 2], [3, -2]])
        for material, name in enumerate(env.robot_names):
            obs = env.get_observation(name)
            self.assertEqual(obs.shape, (70,))
            self.assertTrue(env.agents[name].observation_space.contains(obs))
            self.assertEqual(obs[2], [1, 2, 1][material])
            np.testing.assert_array_equal(obs[4:7], np.eye(3)[material])
            self.assertEqual(env.robot_sensors[name].ray_types[4], material)
            self.assertEqual(obs[7:].reshape(9, 7)[4, 1 + material], 1)
        env.reset(seed=0)
        for material, name in enumerate(env.robot_names):
            obs = env.get_observation(name)
            self.assertEqual(obs[2], [1, 2, 1][material])
            np.testing.assert_array_equal(obs[4:7], np.eye(3)[material])

    def test_pickup_counts_and_delivery_bonus_are_specific_to_material(self):
        env = self.make_env(agents=3, bottles=2, robot_types=[0, 1, 1], waste_types=[1, 0])
        # A plastic robot within pickup distance must leave cardboard untouched.
        self.place(env, [[-1, 0, 0], [2, -2, 0], [-2, 2, 0]], [[-.6, .17], [2, 2]])
        rewards, _, _, info = env.evaluate_env_state()
        self.assertEqual(info['pickups'], {})
        np.testing.assert_array_equal(env.loads, -1)
        self.assertEqual(rewards, dict.fromkeys(env.agents, -env.time_penalty))

        # A cardboard robot can collect it; only its team's counter decreases.
        self.place(env, [[2, -2, 0], [-1, 0, 0], [-2, 2, 0]], [])
        rewards, _, _, info = env.evaluate_env_state()
        self.assertEqual(info['pickups'], {'agrobot_1': 0})
        self.assertAlmostEqual(rewards['agrobot_1'], env.pickup_reward - env.time_penalty)
        self.assertEqual([obs[2] for obs in env.get_observations().values()], [1, 0, 0])
        self.assertEqual(env.get_observation('agrobot_1')[3], 1)

        self.place(env, [[2, -2, 0], [0, 0, 0], [-2, 2, 0]], [])
        rewards, done, _, info = env.evaluate_env_state()
        self.assertFalse(done)  # Plastic still needs delivery.
        self.assertEqual(info['deliveries'], {'agrobot_1': 0})
        self.assertAlmostEqual(rewards['agrobot_0'], -env.time_penalty / 2)
        self.assertAlmostEqual(rewards['agrobot_1'], env.delivery_reward + env.team_delivery_reward - env.time_penalty / 2)
        self.assertAlmostEqual(rewards['agrobot_2'], env.team_delivery_reward - env.time_penalty / 2)
        self.assertEqual([obs[2] for obs in env.get_observations().values()], [1, 0, 0])
        rewards, _, _, info = env.evaluate_env_state()
        self.assertEqual(info['deliveries'], {})
        self.assertEqual(rewards, dict.fromkeys(env.agents, -env.time_penalty / 2))
        env.reset(seed=0)
        self.assertEqual([obs[2] for obs in env.get_observations().values()], [1, 1, 1])

    def test_progress_reward_ignores_visible_waste_of_other_materials(self):
        env = self.make_env(agents=2, robot_types=[0, 1], waste_types=[1])
        for robot in (0, 1):
            with self.subTest(robot=robot):
                poses = [[-2, 2, 0], [-2, 2, 0]]
                poses[robot] = [-1.5, 0, 0]
                self.place(env, poses, [[0, 0]])
                sensor = env.robot_sensors[env.robot_names[robot]]
                env.data.qpos[sensor.qpos_indices[0]] += .1
                mujoco.mj_forward(env.model, env.data)
                rewards = env._approach_rewards()
                self.assertIn(1, sensor.ray_types)
                self.assertAlmostEqual(rewards[env.robot_names[robot]], .1 if robot == 1 else 0)

    def test_all_materials_must_be_delivered_and_simultaneous_bonuses_stay_separate(self):
        env = self.make_env(agents=3, bottles=3, robot_types=[0, 1, 2], waste_types=[0, 1, 2])
        self.place(env, [[-2, -2, 0], [-2, 0, 0], [-2, 2, 0]],
                   [[-1.6, -1.83], [-1.6, .17], [-1.6, 2.17]])
        _, done, _, info = env.evaluate_env_state()
        self.assertFalse(done)
        self.assertEqual(len(info['pickups']), 3)
        self.place(env, [[0, -.25, 0], [0, 0, 0], [0, .25, 0]], [])
        rewards, done, _, info = env.evaluate_env_state()
        self.assertTrue(done)
        self.assertEqual(len(info['deliveries']), 3)
        for name in env.robot_names:
            self.assertAlmostEqual(rewards[name] + info['robot_contact_penalties'][name],
                                   env.delivery_reward + env.team_delivery_reward)

    def test_invalid_material_configurations(self):
        for params in ({'robot_types': [0]}, {'waste_types': [0, 1]},
                       {'robot_types': [0, 3]}, {'waste_types': [-1]},
                       {'waste_types': [1.5]}, {'waste_types': [1]}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                MultiBottleCollection(num_agents=2, num_bottles=1, **params)

    def test_single_team_finishes_without_collecting_distractors(self):
        for material in range(3):
            with self.subTest(material=material):
                env = self.make_env(agents=2, bottles=4, robot_types=[material, material],
                                    waste_types=[material, material, (material + 1) % 3, (material + 2) % 3])
                self.place(env, [[-1, 0, 0], [2, -2, 0]],
                           [[-2, 2], [2, 2], [-.6, .17], [-2, -2]])
                self.assertLessEqual(env._pickup_gap(0, 2), env.pickup_distance)
                rewards, done, _, info = env.evaluate_env_state()
                self.assertFalse(done)
                self.assertEqual(info['pickups'], {})
                self.assertEqual(rewards, dict.fromkeys(env.agents, -env.time_penalty))
                self.assertEqual([obs[2] for obs in env.get_observations().values()], [2, 2])

                self.place(env, [[-1, 0, 0], [2, -2, 0]],
                           [[-.6, .17], [2, 2], [-2, 2], [-2, -2]])
                _, done, _, info = env.evaluate_env_state()
                self.assertEqual(info['pickups'], {'agrobot_0': 0})
                self.assertFalse(done)
                self.assertEqual(info['delivery_fraction'], 0)
                self.assertAlmostEqual(info['step_penalty'], env.time_penalty)
                self.assertEqual([obs[2] for obs in env.get_observations().values()], [1, 1])

                self.place(env, [[0, 0, 0], [2, -2, 0]], [])
                _, done, _, info = env.evaluate_env_state()
                self.assertFalse(done)
                self.assertEqual(info['delivery_fraction'], .5)
                self.assertAlmostEqual(info['step_penalty'], env.time_penalty / 2)

                self.place(env, [[1, 0, 0], [2, -2, 0]],
                           [[0, -1000], [1.4, .17], [-2, 2], [-2, -2]])
                _, done, _, info = env.evaluate_env_state()
                self.assertEqual(info['pickups'], {'agrobot_0': 1})
                self.assertFalse(done)
                self.assertAlmostEqual(info['step_penalty'], env.time_penalty / 2)
                self.place(env, [[0, 0, 0], [2, -2, 0]], [])
                _, done, _, info = env.evaluate_env_state()
                self.assertTrue(done)
                self.assertEqual(info['delivery_fraction'], 1)
                self.assertEqual(info['step_penalty'], 0)
                np.testing.assert_array_equal(env.delivered, [True, True, False, False])
                self.assertEqual([obs[2] for obs in env.get_observations().values()], [0, 0])
                env.reset(seed=0)
                self.assertEqual([obs[2] for obs in env.get_observations().values()], [2, 2])

    def test_remaining_count_updates_on_pickup_delivery_and_reset_for_all_robots(self):
        env = self.make_env(agents=2, bottles=2)
        self.place(env, [[-1, 0, 0], [2, -2, 0]], [[-.6, .17], [2, 2]])
        observations, _, _, _, info = self.tick(env)
        self.assertEqual(info['pickups'], {'agrobot_0': 0})
        self.assertEqual(observations['agrobot_0'][3], 1)
        self.assertEqual(observations['agrobot_1'][3], 0)
        # La bottiglia trasportata resta da consegnare: penalità ancora piena.
        self.assertAlmostEqual(info['step_penalty'], env.time_penalty)
        for obs in observations.values():
            self.assertEqual(obs[2], 1)
        self.place(env, [[0, 0, 0], [2, -2, 0]], [])
        observations, _, _, _, info = self.tick(env)
        self.assertEqual(info['deliveries'], {'agrobot_0': 0})
        self.assertEqual(observations['agrobot_0'][3], 0)
        # Una consegna su due dimezza subito il costo temporale per tutti.
        self.assertAlmostEqual(info['step_penalty'], env.time_penalty / 2)
        _, rewards, _, _, info = self.tick(env)
        self.assertEqual(rewards, dict.fromkeys(env.agents, -env.time_penalty / 2))
        for obs in observations.values():
            self.assertEqual(obs[2], 1)
        env.reset(seed=0)
        self.assertAlmostEqual(self.tick(env)[4]['step_penalty'], env.time_penalty)
        for obs in env.get_observations().values():
            self.assertEqual(obs[2], 2)
            self.assertEqual(obs[3], 0)

    def test_station_position_is_relative_to_robot_heading(self):
        env = self.make_env()
        for yaw, expected in [(0, [-1, 0]), (np.pi / 2, [0, 1]), (np.pi, [1, 0])]:
            with self.subTest(yaw=yaw):
                self.place(env, [[1, 0, yaw]], [[-2, -2]])
                obs = env.get_observation('agrobot_0')
                np.testing.assert_allclose(obs[:2], expected, atol=1e-7)
                self.assertTrue(env.agents['agrobot_0'].observation_space.contains(obs))

    def test_hidden_bottles_and_peers_do_not_change_observations(self):
        env = self.make_env(agents=2)
        self.place(env, [[0, 0, 0], [-3, 3, 0]], [[-2, 0]])
        before = env.get_observation('agrobot_0').copy()
        self.place(env, [[0, 0, 0], [-3, -3, 0]], [[-1, -1]])
        np.testing.assert_array_equal(before, env.get_observation('agrobot_0'))

    def test_pickup_carry_delivery_and_event_rewards_are_paid_once(self):
        env = self.make_env()
        self.place(env, [[-1, 0, 0]], [[-.6, .17]])
        obs, rewards, done, _, info = self.tick(env)
        self.assertEqual(info['pickups'], {'agrobot_0': 0})
        self.assertFalse(done)
        self.assertEqual(env.loads[0], 0)
        self.assertAlmostEqual(rewards['agrobot_0'], env.pickup_reward - env.time_penalty)
        self.assertFalse(env.delivered[0])
        ids = env.bottle_geom_ids[env.mujoco_bottle_ids[0]]
        np.testing.assert_array_equal(env.model.geom_contype[ids], 0)
        np.testing.assert_array_equal(env.model.geom_group[ids], 3)
        initial_x = env.data.xpos[env.robot_mujoco_body_ids['agrobot_0'], 0]
        _, rewards, _, _, info = env.step_all({'agrobot_0': [1, 0]})
        self.assertEqual(info['pickups'], {})
        robot_xy = env.data.xpos[env.robot_mujoco_body_ids['agrobot_0'], :2]
        progress = abs(initial_x) - np.linalg.norm(robot_xy)
        self.assertAlmostEqual(rewards['agrobot_0'], -env.time_penalty + env.approach_reward_scale * progress)
        self.assertGreater(robot_xy[0], initial_x)
        np.testing.assert_allclose(env.data.mocap_pos[env.bottle_mocap_ids[0]], [*robot_xy, env.carry_height])
        # A loaded robot facing away turns in place before returning forward.
        self.place(env, [[-1, 0, np.pi]], [])
        env.step_all({'agrobot_0': [1, 0]})
        self.assertAlmostEqual(env.data.xpos[env.robot_mujoco_body_ids['agrobot_0'], 0], -1, places=5)
        self.assertLess(env.data.qpos[env._mv_qpos_yaw_addr[0]], np.pi)
        self.place(env, [[0, 0, 0]], [])
        obs, rewards, done, _, info = self.tick(env)
        self.assertTrue(done)
        self.assertEqual(info['deliveries'], {'agrobot_0': 0})
        self.assertAlmostEqual(rewards['agrobot_0'], 13.0)
        self.assertEqual(info['delivery_fraction'], 1)
        _, rewards, _, _, info = self.tick(env)
        self.assertEqual(info['deliveries'], {})
        self.assertEqual(rewards['agrobot_0'], 0.0)
        env.reset(seed=0)
        self.assertEqual(env.loads[0], -1)
        self.assertFalse(env.delivered[0])
        np.testing.assert_array_equal(env.model.geom_contype[ids], 1)
        np.testing.assert_array_equal(env.model.geom_group[ids], 2)
        self.assertAlmostEqual(env.data.mocap_pos[env.bottle_mocap_ids[0], 2], env.bottle_heights[0])

    def test_full_robot_cannot_pick_another_bottle_and_ground_bottles_stay_fixed(self):
        env = self.make_env(bottles=2)
        self.place(env, [[-1, 0, 0]], [[-.6, .17], [2, 2]])
        self.tick(env)
        self.assertEqual(env.loads[0], 0)
        self.place(env, [[1, 0, 0]], [[1, 0], [1.4, .17]])
        before = env.data.mocap_pos[env.bottle_mocap_ids[1]].copy()
        for _ in range(4):
            _, _, done, _, info = self.tick(env)
            self.assertFalse(done)
            self.assertEqual(info['pickups'], {})
            self.assertEqual(env.loads[0], 0)
            self.assertEqual(env.carriers[1], -1)
        np.testing.assert_array_equal(before, env.data.mocap_pos[env.bottle_mocap_ids[1]])

    def test_success_needs_every_delivery_and_timeout_keeps_cargo(self):
        env = self.make_env(bottles=2)
        self.place(env, [[-1, 0, 0]], [[-.6, .17], [2, 2]])
        self.tick(env)
        self.place(env, [[0, 0, 0]], [])
        _, _, done, _, info = self.tick(env)
        self.assertFalse(done)
        self.assertEqual(info['delivery_fraction'], .5)
        self.place(env, [[1, 0, 0]], [[0, -1000], [1.4, .17]])
        wrapped = TimeLimitMAEnv(env, max_episode_steps=1)
        _, _, done, timeout, info = self.tick(wrapped)
        self.assertFalse(done)
        self.assertTrue(timeout)
        self.assertEqual(env.loads[0], 1)
        self.assertEqual(info['delivery_fraction'], .5)

    def test_single_robot_can_complete_the_trip_with_motor_actions(self):
        env = self.make_env()
        # Test-only navigation checks reachability; the environment has no controller.
        for _ in range(1000):
            sensor = env.robot_sensors['agrobot_0']
            position = env.data.xpos[sensor.body_id, :2]
            target = (env.data.xpos[env.target_id, :2] if env.loads[0] >= 0 else
                      env.data.mocap_pos[env.bottle_mocap_ids[0], :2])
            direction = sensor.local_xy(target - position)
            angle = np.arctan2(direction[1], direction[0])
            action = [1 if abs(angle) < .5 else 0, np.clip(angle / .2, -1, 1)]
            _, _, done, _, _ = env.step_all({'agrobot_0': action})
            if done:
                break
        self.assertTrue(done)
        self.assertTrue(env.delivered[0])

    def test_shared_policy_has_no_target_assignment_and_pickup_cannot_be_duplicated(self):
        env = self.make_env(agents=2)
        self.place(env, [[-1, 0, 0], [2, 2, 0]], [[-.6, .17]])
        obs, rewards, _, _, _ = self.tick(env)
        self.assertAlmostEqual(rewards['agrobot_0'], env.pickup_reward - env.time_penalty)
        self.assertAlmostEqual(rewards['agrobot_1'], -env.time_penalty)
        self.assertEqual(env.loads.tolist(), [0, -1])
        # Simultaneous arrival is a single pickup, not an advance reservation.
        env.reset(seed=0)
        self.place(env, [[-.4, -.17, 0], [.6, .17, np.pi]], [[0, 0]])
        _, _, _, _, info = self.tick(env)
        self.assertEqual(len(info['pickups']), 1)
        self.assertEqual(int(np.sum(env.loads >= 0)), 1)

    def test_empty_robot_gets_progress_reward_only_for_visible_bottle(self):
        env = self.make_env()
        for speed in (1, -1, 0):
            with self.subTest(speed=speed):
                self.place(env, [[-1.5, 0, 0]], [[0, 0]])
                _, rewards, _, _, info = env.step_all({'agrobot_0': [speed, 0]})
                if speed > 0:
                    self.assertGreater(info['approach_rewards']['agrobot_0'], 0)
                    self.assertGreater(rewards['agrobot_0'], -env.time_penalty)
                elif speed < 0:
                    self.assertLess(info['approach_rewards']['agrobot_0'], 0)
                    self.assertLess(rewards['agrobot_0'], -env.time_penalty)
                else:
                    self.assertEqual(info['approach_rewards']['agrobot_0'], 0)
                    self.assertEqual(rewards['agrobot_0'], -env.time_penalty)
                self.assertEqual(info['pickups'], {})
        env.reset(seed=1)
        self.assertEqual(self.tick(env)[4]['approach_rewards']['agrobot_0'], 0)

    def test_delivery_rewards_actor_and_team_once_without_terminal_step_penalty(self):
        env = self.make_env(agents=2)
        self.place(env, [[-1, 0, 0], [2, -2, 0]], [[-.6, .17]])
        self.tick(env)
        self.place(env, [[0, 0, 0], [2, -2, 0]], [])
        _, rewards, done, _, info = self.tick(env)
        self.assertTrue(done)
        self.assertEqual(info['deliveries'], {'agrobot_0': 0})
        self.assertAlmostEqual(rewards['agrobot_0'], 13.0)
        self.assertAlmostEqual(rewards['agrobot_1'], 3.0)
        _, rewards, _, _, info = self.tick(env)
        self.assertEqual(info['deliveries'], {})
        self.assertEqual(rewards, dict.fromkeys(env.agents, 0.0))

    def test_hidden_bottle_does_not_provide_progress_reward(self):
        env = self.make_env()
        self.place(env, [[-1.5, 0, 0]], [[1.5, 0]])
        _, rewards, _, _, info = env.step_all({'agrobot_0': [1, 0]})
        self.assertEqual(info['approach_rewards']['agrobot_0'], 0)
        self.assertEqual(rewards['agrobot_0'], -env.time_penalty)

    def test_full_robot_gets_progress_reward_toward_station_instead_of_free_bottle(self):
        env = self.make_env(bottles=2)
        self.place(env, [[-1, 0, 0]], [[-.6, .17], [-2, 0]])
        self.tick(env)
        self.assertEqual(env.loads[0], 0)
        for speed in (1, -1, 0):
            with self.subTest(speed=speed):
                self.place(env, [[-1, 0, 0]], [])
                _, _, _, _, info = env.step_all({'agrobot_0': [speed, 0]})
                progress = info['approach_rewards']['agrobot_0']
                if speed != 0:
                    self.assertGreater(progress, 0)  # Station ahead, free bottle behind.
                else:
                    self.assertEqual(progress, 0)
                self.assertEqual(env.loads[0], 0)
                self.assertEqual(info['deliveries'], {})

    def test_other_pickups_and_known_bottle_changes_do_not_reward_stationary_robots(self):
        for bottles in (1, 2):
            with self.subTest(bottles=bottles):
                env = self.make_env(agents=2, bottles=bottles)
                self.place(env, [[-2, -1, 0], [1, 1, 0]], [[1.4, 1.17], [2.5, -2]][:bottles])
                _, _, _, _, info = self.tick(env)
                self.assertEqual(info['pickups'], {'agrobot_1': 0})
                self.assertEqual(info['approach_rewards'], dict.fromkeys(env.agents, 0))
                for known in (True, False, True):
                    env.known_bottles[-1] = known
                    # Keep physical poses fixed: loaded robots now turn even with zero policy actions.
                    rewards, _, _, info = env.evaluate_env_state()
                    self.assertEqual(info['approach_rewards'], dict.fromkeys(env.agents, 0))
                    self.assertEqual(rewards, dict.fromkeys(env.agents, -env.time_penalty))

    def test_progress_reward_is_individual_with_shared_policy(self):
        env = self.make_env(agents=2)
        self.place(env, [[-2, -1, 0], [-2, 1, 0]], [[-.8, -1]])
        _, rewards, _, _, info = env.step_all({'agrobot_0': [1, 0], 'agrobot_1': [0, 0]})
        self.assertEqual(info['pickups'], {})
        self.assertGreater(info['approach_rewards']['agrobot_0'], 0)
        self.assertEqual(info['approach_rewards']['agrobot_1'], 0)
        self.assertGreater(rewards['agrobot_0'], rewards['agrobot_1'])


if __name__ == '__main__':
    unittest.main()
