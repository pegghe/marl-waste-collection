"""Check source identity, local imports and the original MASB3 pipeline."""
from contextlib import redirect_stdout
import hashlib
import importlib
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from masb3 import TimeLimitMAEnv
import masb3.utils as utils
from masb3.algos import get_algo
from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection
from masb3_experiments.training.training_params import get_comparative_PPO_params


ROOT = Path(__file__).resolve().parents[1]


class SourceCopyTest(unittest.TestCase):
    def test_files_match_recorded_source_and_local_changes(self):
        manifest = json.loads((ROOT / 'source_manifest.json').read_text())
        entries = {**manifest['files'], **manifest['local_modules'], **manifest['local_assets']}
        for relative, entry in entries.items():
            with self.subTest(file=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), entry.get('local_sha256', entry['sha256']))

    def test_imports_resolve_inside_this_project(self):
        for name in ['masb3', 'masb3.base', 'masb3.utils', 'masb3.algos', 'masb3.wrappers',
                     'masb3_experiments.envs.multibottle_collection_v0',
                     'masb3_experiments.envs.base_swarm_env',
                     'masb3_experiments.envs.mujoco_camera',
                     'masb3_experiments.envs.raycast', 'masb3_experiments.envs.robot_sensors',
                     'masb3_experiments.envs.physical_models',
                     'masb3_experiments.training.training_params']:
            with self.subTest(module=name):
                module = importlib.import_module(name)
                self.assertTrue(Path(module.__file__).resolve().is_relative_to(ROOT))

    def test_original_ma_train_vec_delegates_to_ma_train_then_ma_evaluate_runs(self):
        torch.set_num_threads(1)
        env = TimeLimitMAEnv(MultiBottleCollection(num_agents=2, num_bottles=2, nrays=9, seed=0,
                                                  robot_types=[0, 1], waste_types=[0, 1]),
                             max_episode_steps=2)
        previous = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
                os.chdir(directory)
                params = get_comparative_PPO_params(num_learning_agents=2, seed=0)
                params.update(n_steps=8, batch_size=8, n_epochs=1, verbose=0)
                with patch.object(utils, 'ma_train', wraps=utils.ma_train) as train:
                    models = utils.ma_train_vec(
                        env, model_algo_map={'robot': (get_algo('sb3', 'PPO'), params)},
                        num_learning_agents=2, total_timesteps_per_model=16,
                        training_iterations=1)
                    train.assert_called_once()
                model = models['robot']
                self.assertEqual(model.num_timesteps, 16)
                self.assertEqual(model.n_envs, 2)
                self.assertEqual(model.observation_space.shape, (70,))
                model.save('policy.zip')
                loaded = get_algo('sb3', 'PPO').load('policy.zip', device='cpu')
                agent_rewards, model_rewards = utils.ma_evaluate(
                    env, {'robot': loaded}, total_episodes=1)
                self.assertEqual(set(agent_rewards), set(env.agents))
                self.assertEqual(set(model_rewards), {'robot'})
        finally:
            os.chdir(previous)
            env.close()


if __name__ == '__main__':
    unittest.main()
