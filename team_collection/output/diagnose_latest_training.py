"""Read-only, seeded evaluation of the latest collection policies.

Run from team_collection. Models and training files are never modified.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from stable_baselines3 import PPO
from masb3 import TimeLimitMAEnv
from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection


def evaluate(model, seed, deterministic, max_steps):
    torch.manual_seed(seed)
    np.random.seed(seed)
    params = dict(num_agents=6, num_bottles=6, arena_size=12,
                  robot_types=[0, 0, 1, 1, 2, 2], waste_types=[0, 0, 1, 1, 2, 2],
                  agent_speed=.15, nrays=9, span_angle_degrees=120,
                  robot_mass=1., bottle_mass=.05, allow_visible_waste_at_spawn=False,
                  render_mode=None, seed=seed)
    started = time.monotonic()
    with redirect_stdout(StringIO()):
        raw = MultiBottleCollection(**params)
        env = TimeLimitMAEnv(raw, max_episode_steps=max_steps)
        observations, _ = env.reset(seed=seed)
    names = raw.robot_names
    counters = [Counter() for _ in names]
    longest_stall = np.zeros(6, dtype=int)
    current_stall = np.zeros(6, dtype=int)
    first_own_seen = [-1] * 6
    first_any_seen = [-1] * 6
    picked_at = [-1] * 6
    delivered_at = [-1] * 6
    nearest_own_robot = np.full(6, np.inf)
    events, snapshots, trajectories = [], [], []
    initial_waste = raw.data.mocap_pos[raw.bottle_mocap_ids, :2].copy()
    geom_to_waste = np.full(raw.model.ngeom, -1, dtype=int)
    for bottle, body in enumerate(raw.mujoco_bottle_ids):
        geom_to_waste[raw.bottle_geom_ids[body]] = bottle
    delivered_2000 = None
    try:
        for step in range(1, max_steps + 1):
            obs = np.stack([observations[name] for name in names])
            positions = raw.data.xpos[raw._mv_robot_ids, :2].copy()
            free = (raw.carriers < 0) & ~raw.delivered
            loaded = raw.loads >= 0
            own_remaining = obs[:, 2] > 0
            visible_bottles = []
            for i, name in enumerate(names):
                sensor = raw.robot_sensors[name]
                geoms = sensor.ray_geomids[sensor.ray_geomids >= 0]
                seen = np.unique(geom_to_waste[geoms])
                seen = seen[seen >= 0]
                visible_bottles.append(seen)
                for b in seen:
                    if first_any_seen[b] < 0:
                        first_any_seen[b] = step
                    if raw.waste_types[b] == raw.robot_types[i] and first_own_seen[b] < 0:
                        first_own_seen[b] = step
                for b in np.flatnonzero(free & (raw.waste_types == raw.robot_types[i])):
                    nearest_own_robot[b] = min(nearest_own_robot[b], np.linalg.norm(initial_waste[b] - positions[i]))
                c = counters[i]
                c['loaded_steps'] += int(loaded[i])
                if loaded[i]:
                    continue
                c['empty_steps'] += 1
                if not own_remaining[i]:
                    c['empty_finished_steps'] += 1
                    continue
                c['search_steps'] += 1
                own_seen = np.any(raw.waste_types[seen] == raw.robot_types[i])
                wrong_seen = np.any(raw.waste_types[seen] != raw.robot_types[i])
                c['own_visible_steps'] += int(own_seen)
                c['wrong_only_visible_steps'] += int(wrong_seen and not own_seen)
                c['no_waste_visible_steps'] += int(not len(seen))
                c['near_boundary_search_steps'] += int(np.max(np.abs(positions[i])) > raw.robot_position_limit - .25)
            actions, _ = model.predict(obs, deterministic=deterministic)
            observations, rewards, terminated, truncated, info = env.step_all(dict(zip(names, actions)))
            after = raw.data.xpos[raw._mv_robot_ids, :2].copy()
            movement = np.linalg.norm(after - positions, axis=1)
            for i, name in enumerate(names):
                c = counters[i]
                c['reward'] += float(rewards[name])
                c['path_meters'] += float(movement[i])
                c['contact_steps'] += int(info['robot_contact_penalties'][name] > 0)
                if not loaded[i] and own_remaining[i]:
                    c['search_path_meters'] += float(movement[i])
                    stalled = movement[i] < .001
                    c['search_stalled_steps'] += int(stalled)
                    c['search_commanded_but_stalled_steps'] += int(stalled and abs(actions[i, 0]) > .5)
                    current_stall[i] = current_stall[i] + 1 if stalled else 0
                    longest_stall[i] = max(longest_stall[i], current_stall[i])
                    for kind, selection in [('own', raw.waste_types[visible_bottles[i]] == raw.robot_types[i]),
                                            ('wrong', raw.waste_types[visible_bottles[i]] != raw.robot_types[i])]:
                        targets = visible_bottles[i][selection]
                        if len(targets):
                            before_dist = np.linalg.norm(initial_waste[targets] - positions[i], axis=1).min()
                            after_dist = np.linalg.norm(initial_waste[targets] - after[i], axis=1).min()
                            c[f'{kind}_visible_progress_meters'] += float(before_dist - after_dist)
                            c[f'{kind}_visible_approach_steps'] += int(before_dist - after_dist > .001)
                else:
                    current_stall[i] = 0
            for kind in ('pickups', 'deliveries'):
                for name, bottle in info[kind].items():
                    events.append(dict(step=step, event=kind, robot=name, bottle=int(bottle), material=int(raw.waste_types[bottle])))
                    (picked_at if kind == 'pickups' else delivered_at)[bottle] = step
            trajectories.append(after.tolist())
            if step == 2000:
                delivered_2000 = raw.delivered.tolist()
            if step % 250 == 0 or terminated or truncated:
                snapshots.append(dict(step=step, positions=after.tolist(),
                                      loads=raw.loads.tolist(), delivered=raw.delivered.tolist(),
                                      actions=actions.tolist()))
            if terminated or truncated:
                break
        if delivered_2000 is None:
            delivered_2000 = raw.delivered.tolist()
        return dict(seed=seed, deterministic=deterministic, steps=step,
                    success=bool(info['is_success']), success_at_2000=bool(all(delivered_2000)),
                    delivered_at_2000=delivered_2000, delivered=raw.delivered.tolist(),
                    delivered_by_material=[int(np.count_nonzero(raw.delivered & (raw.waste_types == m))) for m in range(3)],
                    final_loads=raw.loads.tolist(), first_own_seen=first_own_seen,
                    first_any_seen=first_any_seen, picked_at=picked_at, delivered_at=delivered_at,
                    nearest_own_robot_meters=nearest_own_robot.tolist(),
                    initial_waste_positions=initial_waste.tolist(),
                    per_robot=[dict(material=int(raw.robot_types[i]), longest_search_stall=int(longest_stall[i]), **c)
                               for i, c in enumerate(counters)],
                    events=events, snapshots=snapshots, trajectories=trajectories,
                    wall_seconds=time.monotonic() - started)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', nargs='+', default=['latest_sampled', 'previous_sampled', 'latest_deterministic'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[101, 202, 303, 404, 505, 606])
    parser.add_argument('--max-steps', type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prefix = 'model_bottle_collection_PPO_6a6b_ratio_1.0_clone_-1_plastic_paper_other_12x12_'
    output = Path(__file__).resolve().parent / 'latest_training_diagnostic'
    output.mkdir(exist_ok=True)
    for variant in args.variants:
        model_path = Path('policies') / (prefix + ('continued' if variant.startswith('previous') else 'continued_2'))
        model = PPO.load(model_path, device='cpu')
        result = dict(model=str(model_path), model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                      timesteps=model.num_timesteps, action_std=model.policy.log_std.detach().exp().tolist(),
                      protocol=dict(arena_size=12, ray_length=2.5, max_steps=args.max_steps,
                                    hidden_spawn=True, seeds=args.seeds, deterministic=variant.endswith('deterministic')),
                      episodes=[])
        for seed in args.seeds:
            record = evaluate(model, seed, variant.endswith('deterministic'), args.max_steps)
            result['episodes'].append(record)
            (output / (variant + '.json')).write_text(json.dumps(result, indent=2) + '\n')
            short = {k: record[k] for k in ('seed', 'steps', 'success', 'success_at_2000', 'delivered_by_material',
                                            'first_own_seen', 'picked_at', 'delivered_at', 'wall_seconds')}
            print(variant, json.dumps(short), flush=True)


if __name__ == '__main__':
    main()
