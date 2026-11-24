"""Success reaches the trainer and counts shared episodes only once."""
import unittest
from types import SimpleNamespace
from stable_baselines3.common.logger import configure
from masb3.utils import EpisodeSuccessCallback
from masb3.base import MultiAgentSharedVecEnv
from masb3 import TimeLimitMAEnv
from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection
import numpy as np


class SuccessLoggingTest(unittest.TestCase):
    def test_mean_counts_completed_world_episodes(self):
        callback = EpisodeSuccessCallback()
        callback.model = SimpleNamespace(logger=configure(folder=None, format_strings=[]))
        for success in (True, False):
            callback.locals = {'dones': [True, True],
                               'infos': [{'is_success': success}] * 2}
            callback._on_step()
        self.assertEqual(list(callback.successes), [1.0, 0.0])
        self.assertEqual(callback.logger.name_to_value['rollout/ep_success_mean'], .5)
        callback.locals = {'dones': [False], 'infos': [{'is_success': True}]}
        callback._on_step()
        self.assertEqual(len(callback.successes), 2)

    def test_terminal_success_survives_vector_auto_reset(self):
        env = MultiBottleCollection(num_agents=2, seed=0)
        self.addCleanup(env.close)
        vec = MultiAgentSharedVecEnv(TimeLimitMAEnv(env, max_episode_steps=1), list(env.agents))
        vec.reset()
        for success in (False, True):
            if success:
                env.delivered[:] = True
            _, _, dones, infos = vec.step(np.zeros((2, 2)))
            self.assertTrue(dones.all())
            self.assertTrue(all(info['is_success'] == success for info in infos))
