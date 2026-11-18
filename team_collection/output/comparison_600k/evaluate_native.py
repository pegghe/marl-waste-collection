"""Compare saved 600k checkpoints on their native environments, without training."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from contextlib import redirect_stdout
from io import StringIO

parser = argparse.ArgumentParser()
parser.add_argument('--variant', choices=['original', 'physical'], required=True)
parser.add_argument('--episodes', type=int, default=20)
args = parser.parse_args()
team = Path(__file__).resolve().parents[2]
output = Path(__file__).resolve().parent
if args.variant == 'original':
    repo = team.parents[1] / 'Multiagents/masb3-experiments'
    library = team.parents[1] / 'Multiagents/masb3'
    sys.path[:0] = [str(repo), str(library)]
else:
    repo = team
    sys.path.insert(0, str(team))

import numpy as np
import torch
from stable_baselines3 import PPO
from masb3 import TimeLimitMAEnv

if args.variant == 'original':
    import masb3_experiments.envs.multiblock_push_ray_v0 as environment_module
    cls = environment_module.MultiBlockPushRay
    params = dict(num_agents=6, num_blocks=1, agent_speed=.1, nrays=10,
                  span_angle_degrees=180, block_density=4000, random_shapes=True)
    checkpoint = team / 'checkpoints/robot_PPO_block_push_6a1b_ratio_1.0_clone_-1_baseline/rl_model_600000_steps.zip'
    pending_attribute = 'pending_block_ids'
    object_attribute = 'mujoco_block_ids'
else:
    import masb3_experiments.envs.multibottle_push_ray_v0 as environment_module
    cls = environment_module.MultiBottlePushRay
    params = dict(num_agents=6, num_bottles=1, agent_speed=.1, nrays=9,
                  span_angle_degrees=120, bottle_mass=.05, robot_mass=1.)
    checkpoint = team / 'checkpoints/robot_PPO_bottle_push_6a1b_ratio_1.0_clone_-1_physical_bottles/rl_model_600000_steps.zip'
    pending_attribute = 'pending_bottle_ids'
    object_attribute = 'mujoco_bottle_ids'
assert Path(environment_module.__file__).resolve().is_relative_to(repo)
torch.set_num_threads(1)
model = PPO.load(checkpoint, device='cpu')
assert model.num_timesteps == 600000
assert model.n_envs == 6
records = []
env = TimeLimitMAEnv(cls(**params, render_mode=None, seed=0), max_episode_steps=3000)
try:
    names = list(env.agents)
    assert model.observation_space == env.agents[names[0]].observation_space
    for seed in range(args.episodes):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        started = time.monotonic()
        with redirect_stdout(StringIO()):
            observations, _ = env.reset(seed=seed)
            initial = {name: env.data.xpos[body, :2].copy()
                       for name, body in env.robot_mujoco_body_ids.items()}
            totals = dict.fromkeys(names, 0.)
            for step in range(1, 3001):
                actions, _ = model.predict(np.stack([observations[name] for name in names]),
                                           deterministic=False)
                observations, rewards, terminated, truncated, _ = env.step_all(dict(zip(names, actions)))
                for name in names:
                    totals[name] += float(rewards[name])
                if terminated or truncated:
                    break
        remaining = len(getattr(env, pending_attribute))
        displacement = [float(np.linalg.norm(env.data.xpos[body, :2] - initial[name]))
                        for name, body in env.robot_mujoco_body_ids.items()]
        record = dict(seed=seed, success=remaining == 0, steps=step,
                      delivered=1 - remaining, mean_agent_reward=float(np.mean(list(totals.values()))),
                      rewards=totals, mean_robot_displacement=float(np.mean(displacement)),
                      wall_seconds=time.monotonic() - started)
        records.append(record)
        print(f'{args.variant}: seed={seed}, success={record["success"]}, steps={step}, reward={record["mean_agent_reward"]:.2f}', flush=True)
        result = dict(variant=args.variant, environment=str(Path(environment_module.__file__).resolve()),
                      environment_sha256=hashlib.sha256(Path(environment_module.__file__).read_bytes()).hexdigest(),
                      checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      timesteps=model.num_timesteps, observation_size=model.observation_space.shape[0],
                      parameters=params, protocol=dict(episodes=args.episodes, seeds=list(range(args.episodes)),
                                                      max_steps=3000, deterministic=False, render=False),
                      records=records,
                      successes=sum(int(r['success']) for r in records),
                      completed_episodes=len(records),
                      mean_steps=float(np.mean([r['steps'] for r in records])),
                      mean_agent_reward=float(np.mean([r['mean_agent_reward'] for r in records])))
        (output / f'{args.variant}.json').write_text(json.dumps(result, indent=2) + '\n')
finally:
    env.close()
