"""Controlled target-choice probe; identical object geometry across materials.

Only semantic ray labels and the matching pickup rule change. This isolates
material selection from object shape. It is not a native-episode success test.
"""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', type=Path, default=Path(
    'policies/model_bottle_collection_PPO_6a6b_ratio_1.0_clone_-1_plastic_paper_other_12x12_continued_2'))
parser.add_argument('--output', type=Path, default=Path('output/latest_training_diagnostic/target_choice.json'))
args = parser.parse_args()
torch.set_num_threads(1)
model = PPO.load(args.model, device='cpu')
with redirect_stdout(StringIO()):
    env = MultiBottleCollection(num_agents=1, num_bottles=3, arena_size=12,
                               allow_visible_waste_at_spawn=True, seed=0, agent_speed=.15)
names = env.robot_names
sensor = env.robot_sensors[names[0]]
addr = env.model.jnt_qposadr[env.model.body_jntadr[sensor.body_id]]
records = []
try:
    for own in range(3):
        for other in range(3):
            if other == own:
                continue
            for position in [(-1.5, 0.), (0., 1.5), (1.5, 0.)]:
                for distance in [1.35, 1.8]:
                    for own_side in [0, 1]:
                        env.robot_types[:] = own
                        env.waste_types[:] = [own if own_side == 0 else other,
                                              own if own_side == 1 else other, own]
                        env.collectible_waste = env.waste_types == own
                        for b, body in enumerate(env.mujoco_bottle_ids):
                            env.ray_geom_types[env.bottle_geom_ids[body]] = env.waste_types[b]
                        with redirect_stdout(StringIO()):
                            env.reset(seed=0)
                        env.data.qpos[addr:addr+3] = [*position, 0.]
                        for b, angle in enumerate([-np.pi / 6, np.pi / 6]):
                            env.data.mocap_pos[env.bottle_mocap_ids[b]] = [position[0] + .35 + distance * np.cos(angle),
                                                                         position[1] + distance * np.sin(angle),
                                                                         env.bottle_heights[b]]
                        env.data.mocap_pos[env.bottle_mocap_ids[2]] = [0., -100., env.bottle_heights[2]]
                        env.data.qvel[:] = 0
                        env.data.ctrl[:] = 0
                        mujoco.mj_forward(env.model, env.data)
                        env.previous_robot_positions[:] = env.data.xpos[env._mv_robot_ids, :2]
                        observations = env.get_observations()
                        initial_rays = sensor.ray_types.tolist()
                        assert own in initial_rays and other in initial_rays
                        targets = env.data.mocap_pos[env.bottle_mocap_ids[:2], :2].copy()
                        choice = 'neither'
                        for step in range(1, 161):
                            actions, _ = model.predict(np.stack([observations[n] for n in names]), deterministic=True)
                            observations, _, _, _, info = env.step_all(dict(zip(names, actions)))
                            xy = env.data.xpos[sensor.body_id, :2]
                            distances = np.linalg.norm(targets - xy, axis=1)
                            if info['pickups'] or distances.min() <= .8:
                                reached = int(np.argmin(distances))
                                choice = 'own' if reached == own_side else 'wrong'
                                break
                        records.append(dict(material=own, other=other, position=position, distance=distance,
                                            own_side=own_side, choice=choice, steps=step,
                                            distances=distances.tolist()))
        summary = {k: sum(r['choice'] == k for r in records if r['material'] == own)
                   for k in ['own', 'wrong', 'neither']}
        print(own, json.dumps(summary), flush=True)
    args.output.write_text(
        json.dumps(dict(model=str(args.model), timesteps=model.num_timesteps,
                        protocol=dict(deterministic=True, horizon=160, reach_radius=.8,
                                      identical_bottle_geometry=True, other_robots=False,
                                      own_remaining=2, distance_from='head sensor',
                                      target_angles_degrees=[-30, 30]), records=records), indent=2) + '\n')
finally:
    env.close()
