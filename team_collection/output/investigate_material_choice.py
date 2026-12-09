"""Audit PPO rollout attribution and test which inputs change target choice."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations, product
from pathlib import Path
import json
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor

from masb3 import TimeLimitMAEnv
from masb3.base import MultiAgentSharedVecEnv
from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection

SEEDS = (101, 202, 303)
MATERIALS = (0, 0, 1, 1, 2, 2)
RUN = '6a6b_ratio_1.0_clone_-1_plastic_paper_other_12x12_continued_2'
CHECKPOINTS = {
    '2915232': Path('checkpoints', f'robot_PPO_bottle_collection_{RUN}', 'rl_model_2915232_steps.zip'),
    '4018176': Path('policies', f'model_bottle_collection_PPO_{RUN}'),
}
OUTPUT = Path('output/latest_training_diagnostic/material_choice_investigation.json')


class AuditedCollection(MultiBottleCollection):
    def __init__(self, seed):
        super().__init__(num_agents=6, num_bottles=6, robot_types=MATERIALS, waste_types=MATERIALS,
                         arena_size=12, agent_speed=.15, seed=seed, render_mode=None)
        self.geom_to_bottle = np.full(self.model.ngeom, -1, dtype=int)
        for iid, body in enumerate(self.mujoco_bottle_ids):
            self.geom_to_bottle[self.bottle_geom_ids[body]] = iid
        self.steps = []

    def visible(self):
        return [set(self.geom_to_bottle[sensor.ray_geomids[sensor.ray_geomids >= 0]]) - {-1}
                for sensor in self.robot_sensors.values()]

    def step_agent(self, name, action):
        self.applied[name] = action.copy()
        return super().step_agent(name, action)

    def step_all(self, actions):
        self.applied = {}
        before_obs = self.previous_observation
        before_visible = self.visible()
        waste = self.data.mocap_pos[self.bottle_mocap_ids, :2].copy()
        free = set(np.flatnonzero((self.carriers < 0) & ~self.delivered))
        loaded = self.loads >= 0
        self.recording = True
        try:
            obs, rewards, terminated, truncated, info = super().step_all(actions)
        finally:
            self.recording = False
        before, after = self.reward_positions
        station = self.data.xpos[self.target_id, :2]
        events = Counter(self.waste_types[b] for b in info['deliveries'].values())
        rows = {}
        for i, name in enumerate(self.robot_names):
            own = free.intersection(np.flatnonzero(self.waste_types == self.robot_types[i]))
            own_before = before_visible[i] & own
            own_after = self.before_pickup_visible[i] & own
            wrong_before = (before_visible[i] & free) - own

            def distance_change(points):
                return float(np.linalg.norm(points - before[i], axis=1).min()
                             - np.linalg.norm(points - after[i], axis=1).min()) if len(points) else 0.

            progress = distance_change(station[None] if loaded[i] else waste[sorted(own_after)])
            assert abs(progress - info['approach_rewards'][name]) < 1e-10
            expected_reward = (progress - info['step_penalty'] - info['robot_contact_penalties'][name]
                               + 10 * (name in info['pickups']) + 10 * (name in info['deliveries'])
                               + 3 * events[self.robot_types[i]])
            assert abs(expected_reward - rewards[name]) < 1e-10
            rows[name] = dict(loaded=bool(loaded[i]), own_left=bool(own), own_before=bool(own_before),
                              own_after=bool(own_after), wrong_before=bool(wrong_before), progress=progress,
                              lost_own_progress=distance_change(waste[sorted(own_before - own_after)]),
                              wrong_progress=distance_change(waste[sorted(wrong_before)]),
                              reward=float(rewards[name]), time_cost=float(info['step_penalty']))
        self.steps.append((before_obs, self.applied, obs, rewards, rows, info['is_success']))
        return obs, rewards, terminated, truncated, info

    def _approach_rewards(self):
        recording = getattr(self, 'recording', False)
        if recording:
            self.reward_positions = (self.previous_robot_positions.copy(),
                                     self.data.xpos[self._mv_robot_ids, :2].copy())
        rewards = super()._approach_rewards()
        if recording:
            self.before_pickup_visible = self.visible()
        return rewards


class RolloutAudit(BaseCallback):
    def __init__(self, raw, order):
        super().__init__()
        self.raw = raw
        self.order = order
        self.references = []

    def _on_step(self):
        before, applied, after, rewards, _, _ = self.raw.steps[-1]
        ordered_obs = np.stack([before[n] for n in self.order])
        np.testing.assert_array_equal(self.model._last_obs, ordered_obs)
        ordered_actions = np.stack([applied[n] for n in self.order])
        np.testing.assert_array_equal(self.locals['clipped_actions'], ordered_actions)
        ordered_rewards = np.array([rewards[n] for n in self.order], dtype=np.float32)
        np.testing.assert_array_equal(self.locals['rewards'], ordered_rewards)
        for i, name in enumerate(self.order):
            if self.locals['dones'][i]:
                np.testing.assert_array_equal(self.locals['infos'][i]['terminal_observation'], after[name])
            else:
                np.testing.assert_array_equal(self.locals['new_obs'][i], after[name])
        adjusted = ordered_rewards.copy()
        terminal_count = 0
        for i, action_info in enumerate(self.locals['infos']):
            if action_info.get('TimeLimit.truncated', False):
                with torch.no_grad():
                    terminal = self.model.policy.obs_to_tensor(after[self.order[i]])[0]
                    adjusted[i] += self.model.gamma * self.model.policy.predict_values(terminal)[0].item()
                terminal_count += 1
        self.references.append((ordered_obs, self.locals['actions'].copy(), adjusted, terminal_count))
        return True


def collect(path, seed):
    with redirect_stdout(StringIO()):
        raw = AuditedCollection(seed)
    order = random.Random(seed).sample(raw.robot_names, 6)
    vec = VecMonitor(MultiAgentSharedVecEnv(TimeLimitMAEnv(raw, 2000), order))
    try:
        model = PPO.load(path, env=vec, device='cpu', tensorboard_log=None, seed=seed, verbose=0)
        callback = RolloutAudit(raw, order)
        _, callback = model._setup_learn(model.n_steps * vec.num_envs, callback=callback)
        buffer = model.rollout_buffer
        assert model.collect_rollouts(vec, callback, buffer, model.n_steps)
        for attr, j in [('observations', 0), ('actions', 1), ('rewards', 2)]:
            np.testing.assert_allclose(getattr(buffer, attr), np.stack([r[j] for r in callback.references]),
                                       rtol=2e-6, atol=1e-6)
        return [row for step in raw.steps for row in step[4].values()], dict(
            seed=seed, slot_order=order, world_steps=len(raw.steps), transitions=len(raw.steps) * 6,
            timeout_slots=sum(r[3] for r in callback.references), successful_episodes=sum(s[5] for s in raw.steps))
    finally:
        vec.close()


def summarize_progress(rows):
    searching = [r for r in rows if not r['loaded'] and r['own_left']]
    positive = [r for r in searching if r['progress'] > 1e-8]
    wrong_only_advance = [r for r in searching if r['wrong_before'] and not r['own_before']
                          and r['wrong_progress'] > .001]
    both_advance_wrong = [r for r in searching if r['own_before'] and r['wrong_before']
                          and r['wrong_progress'] > .001]
    lost = [r for r in searching if r['own_before'] and not r['own_after']]
    return dict(search_steps=len(searching), own_visible_before=sum(r['own_before'] for r in searching),
                positive_progress=len(positive), positive_progress_median=float(np.median([r['progress'] for r in positive])),
                positive_progress_without_own_before=sum(not r['own_before'] for r in positive),
                lost_all_own_visibility=len(lost), lost_all_own_visibility_while_moving_away=sum(
                    r['lost_own_progress'] < -.001 for r in lost),
                wrong_only_advance=len(wrong_only_advance), wrong_only_advance_positive_progress=sum(
                    r['progress'] > 1e-8 for r in wrong_only_advance),
                wrong_only_advance_positive_total=sum(r['reward'] > 1e-8 for r in wrong_only_advance),
                wrong_only_advance_without_own_either=len([r for r in wrong_only_advance if not r['own_after']]),
                wrong_only_advance_without_own_either_positive_progress=sum(
                    r['progress'] > 1e-8 and not r['own_after'] for r in wrong_only_advance),
                both_visible_advance_wrong=len(both_advance_wrong), both_visible_advance_wrong_positive_progress=sum(
                    r['progress'] > 1e-8 for r in both_advance_wrong),
                median_time_cost=float(np.median([r['time_cost'] for r in searching])))


def choice_observations(env, name, position, yaw, distance, angle, labels):
    sensor = env.robot_sensors[name]
    addr = env.model.jnt_qposadr[env.model.body_jntadr[sensor.body_id]]
    env.data.qpos[addr:addr + 3] = [*position, yaw]
    center = np.array(position) + .35 * np.array([np.cos(yaw), np.sin(yaw)])
    for iid, offset in enumerate((-angle, angle)):
        target_angle = yaw + offset
        xy = center + distance * np.array([np.cos(target_angle), np.sin(target_angle)])
        env.data.mocap_pos[env.bottle_mocap_ids[iid]] = [*xy, env.bottle_heights[iid]]
        env.data.mocap_quat[env.bottle_mocap_ids[iid]] = [1., 0., 0., 0.]
        env.ray_geom_types[env.bottle_geom_ids[env.mujoco_bottle_ids[iid]]] = labels[iid]
    mujoco.mj_forward(env.model, env.data)
    obs = env.get_observation(name)
    assert labels[0] in sensor.ray_types and labels[1] in sensor.ray_types
    cases = np.repeat(obs[None], 4, axis=0)
    for i, material in enumerate((*labels, *labels)):
        cases[i, 2] = 2
        cases[i, 4:7] = np.eye(3)[material]
        if i >= 2:
            rays = cases[i, 7:].reshape(9, 7)
            rays[:] = [1., 0., 0., 0., 0., 0., 1.]
    return cases


def team_probe(models):
    with redirect_stdout(StringIO()):
        env = MultiBottleCollection(num_agents=1, num_bottles=2, arena_size=12, agent_speed=.15, seed=0)
        env.reset(seed=0)
    pairs = list(combinations(range(3), 2))
    cases, labels_by_case = [], []
    try:
        for position, yaw, distance, angle, pair, mirrored in product(
                [(-2., 0.), (0., -2.), (2., 0.), (0., 2.)], [0., np.pi / 2, np.pi, -np.pi / 2],
                [1.35, 1.8, 2.2], np.deg2rad([30., 45.]), pairs, [False, True]):
            labels = pair[::-1] if mirrored else pair
            cases.append(choice_observations(env, env.robot_names[0], position, yaw, distance, angle, labels))
            labels_by_case.append(labels)
    finally:
        env.close()
    cases = np.stack(cases)
    np.testing.assert_array_equal(cases[:, 0, :4], cases[:, 1, :4])
    np.testing.assert_array_equal(cases[:, 0, 7:], cases[:, 1, 7:])
    results = {}
    for step, model in models.items():
        with torch.no_grad():
            tensor = model.policy.obs_to_tensor(cases.reshape(-1, 70))[0]
            mu = model.policy.get_distribution(tensor).distribution.mean.cpu().numpy().reshape(-1, 4, 2)
        turns = mu[:, :, 1]
        left, right, blank_left, blank_right = turns.T
        labels = np.asarray(labels_by_case)
        result = dict(
            scenes=len(cases), both_turn_to_own=int(np.count_nonzero((left < 0) & (right > 0))),
            both_turn_to_wrong=int(np.count_nonzero((left > 0) & (right < 0))),
            same_turn_direction=int(np.count_nonzero(left * right > 0)),
            sign_changed=int(np.count_nonzero(left * right < 0)),
            abs_turn_change_median=float(np.median(np.abs(right - left))),
            abs_turn_change_without_waste_median=float(np.median(np.abs(blank_right - blank_left))),
            turn_toward_own_by_material=[int(np.count_nonzero((labels[:, 0] == m) & (left < 0))
                                              + np.count_nonzero((labels[:, 1] == m) & (right > 0))) for m in range(3)],
            scenes_by_material=[int(np.count_nonzero(labels == m)) for m in range(3)],
        )
        results[step] = result
    return results


def main():
    torch.set_num_threads(1)
    models = {step: PPO.load(path, device='cpu') for step, path in CHECKPOINTS.items()}
    assert all(int(step) == model.num_timesteps for step, model in models.items())
    result = dict(team_only_probe=team_probe(models), native_rollouts={})
    print('team_only_probe', json.dumps(result['team_only_probe']), flush=True)
    for step, path in CHECKPOINTS.items():
        rows, runs = [], []
        for seed in SEEDS:
            new_rows, run = collect(path, seed)
            rows.extend(new_rows)
            runs.append(run)
            print(step, json.dumps(run), flush=True)
        result['native_rollouts'][step] = dict(runs=runs, progress=summarize_progress(rows))
        print(step, json.dumps(result['native_rollouts'][step]['progress']), flush=True)
        OUTPUT.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
