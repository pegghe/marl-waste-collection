from masb3_experiments.envs.multibottle_collection_v0 import MultiBottleCollection
from masb3 import TimeLimitMAEnv
from masb3.utils import ma_train_vec, ma_evaluate
from masb3_experiments.training.training_params import get_default_params
from masb3.algos import AVAILABLE_ALGO_NAMES, get_algo, get_algo_name, is_algo, supports_replay_buffer

import argparse
import hashlib
import math
import logging
import random
import re


def parse_conf_string(conf_str):
    pattern = r'(?P<agents>\d+)a(?P<bottles>\d+)b'
    match = re.fullmatch(pattern, conf_str)
    if not match:
        raise ValueError(f"Invalid configuration string: {conf_str}")
    return int(match.group('agents')), int(match.group('bottles'))


if __name__ == "__main__":

    logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

    parser = argparse.ArgumentParser(description="Train and evaluate bottle pickup and station delivery.")
    parser.add_argument("-c", "--conf", type=str, help="Experiment configuration string, e.g. '16a4b'.")
    parser.add_argument("-t", "--train", type=int, help="Train for the steps provided.")
    parser.add_argument("-w", "--worldsteps", action="store_true", help="Steps will be interpreted as world steps.")
    parser.add_argument("-l", "--load", type=str, help="Load policy and continue training / evaluate.")
    parser.add_argument("-a", "--algorithm", type=str, default="PPO", choices=AVAILABLE_ALGO_NAMES, help="RL algorithm to use.")
    parser.add_argument("--backend", type=str, default="sb3", choices=["sb3", "sbx"], help="RL algorithm backend to use.")
    parser.add_argument("-n", "--name", type=str, help="Name of the experiment.")
    parser.add_argument("-v", "--video", action="store_true", help="Generate video in the 'videos' directory.")
    parser.add_argument("--human", action="store_true", help="Render evaluation in a human-viewer window.")
    parser.add_argument("-r", "--ratio", type=float, default=1.0, help="Ratio of learning agents. Default is 1.0 (all agents learn). A ratio of 0 would mean only 1 learning agent.")
    parser.add_argument("-p", "--policy-clone-freq", type=int, default=-1, help="Frequency (in episodes) to perform policy cloning. Default is -1 (continuous cloning).")

    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes (default: 10).")

    parser.add_argument("--arena-size", type=float, default=8.0, help="Square arena side in meters, at least 8 (e.g. 14 for 14x14).")
    parser.add_argument("--allow-visible-waste-at-spawn", action="store_true",
                        help="Allow waste to start within ray range while keeping it spaced apart.")
    parser.add_argument("--robot-types", type=int, nargs='+', choices=[0, 1, 2],
                        help="One material per robot: 0=plastic, 1=cardboard, 2=residual. Default: all plastic.")
    parser.add_argument("--waste-types", type=int, nargs='+', choices=[0, 1, 2],
                        help="One material per waste item, using the same IDs. Default: all plastic.")

    args = parser.parse_args()
    if not math.isfinite(args.arena_size) or args.arena_size < 8:
        parser.error("--arena-size must be finite and at least 8 meters")
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    train = args.train is not None
    generate_video = args.video
    policy_to_load = args.load
    if args.human and generate_video:
        raise ValueError("--human and --video are mutually exclusive.")
    if train:
        print("Training mode activated.")
    else:
        print("Testing mode activated.")
    if policy_to_load is not None:
        print(f"Loading previous model from {policy_to_load}.")

    robot_algo = get_algo(args.backend, args.algorithm)
    robot_algo_name = get_algo_name(robot_algo)

    prefix = "bottle_collection"
    num_robots, num_bottles = parse_conf_string(args.conf) if args.conf else (16, 4)
    base_conf = f"{num_robots}a{num_bottles}b"
    bottle_mass = 0.05
    robot_mass = 1.0
    nrays = 9
    span_angle_degrees = 120
    experiment_name = f"{base_conf}_{args.name}" if args.name else base_conf
    if args.name:
        seed = int(hashlib.sha256(args.name.encode()).hexdigest(), 16) % (2**31)
    else:
        seed = random.randint(0, 2**31 - 1)

    ratio = args.ratio
    num_learning_agents = int(max(1, num_robots * ratio))
    experiment_name = f"{base_conf}_ratio_{ratio}_clone_{args.policy_clone_freq}_{args.name}"

    print("Using default parameters")
    robot_algo_params = get_default_params(
        robot_algo,
        num_learning_agents=num_learning_agents,
        seed=seed,
        backend=args.backend,
    )

    if is_algo(robot_algo, "PPO") and args.backend == "sb3":
        robot_algo_params['use_sde'] = False
    elif is_algo(robot_algo, "RecurrentPPO"):
        robot_algo_params['policy'] = "MlpLstmPolicy"

    robot_algo_label = robot_algo_name if args.backend == "sb3" else f"{args.backend}_{robot_algo_name}"
    robot_model_path_to_save = f"policies/model_{prefix}_{robot_algo_label}_{experiment_name}"
    robot_model_path_to_load = policy_to_load if policy_to_load is not None else robot_model_path_to_save

    env_params = {'num_agents': num_robots,
                  'arena_size': args.arena_size,
                  'allow_visible_waste_at_spawn': args.allow_visible_waste_at_spawn,
                  'num_bottles': num_bottles,
                  'robot_types': args.robot_types,
                  'waste_types': args.waste_types,
                  'agent_speed': 0.15,
                  'nrays': nrays,
                  'span_angle_degrees': span_angle_degrees,
                  'bottle_mass': bottle_mass,
                  'robot_mass': robot_mass,
                  'seed': seed,
                  'use_first_agent_camera': False,
                  'max_geom': 10_000,
                  }

    if train:
        ma_env = MultiBottleCollection(**env_params, render_mode=None)
        ma_env = TimeLimitMAEnv(ma_env, max_episode_steps=2000)

        model_algo_map = {'robot': (robot_algo, robot_algo_params)}

        models_to_load = {}
        if policy_to_load is not None:
            models_to_load['robot'] = robot_model_path_to_load

        models_to_train = '__all__'

        total_timesteps = args.train  # Training based on learning steps (default)
        if args.worldsteps:
            total_timesteps *= num_learning_agents  # Training based on fixed world steps

        trained_models = ma_train_vec(ma_env, model_algo_map=model_algo_map, num_learning_agents=num_learning_agents,
                 models_to_train=models_to_train, models_to_load=models_to_load,
                 total_timesteps_per_model=total_timesteps, training_iterations=1,
                 tb_log_suffix=f"{prefix}_{experiment_name}", policy_cloning_frequency=args.policy_clone_freq)

        ma_env.close()

        trained_models['robot'].save(robot_model_path_to_save)
        if supports_replay_buffer(trained_models['robot']):
            trained_models['robot'].save_replay_buffer(robot_model_path_to_save + ".pkl")
        robot_model_path_to_load = robot_model_path_to_save
        quit()
        
    # TESTING SECTION
    render_mode = "human" if args.human else None
    record_video_prefix = None
    if generate_video:
        render_mode = "rgb_array"
        record_video_prefix = f"{prefix}_{experiment_name}"

    ma_env = MultiBottleCollection(**env_params, render_mode=render_mode)
    ma_env = TimeLimitMAEnv(ma_env, max_episode_steps=3000)

    model_robot = robot_algo.load(robot_model_path_to_load)
    models = {'robot':model_robot}

    total_episodes = args.episodes

    print(f"Evaluating models for {total_episodes} episodes...")
    avg_agent, avg_model, success_rate = ma_evaluate(ma_env, models, total_episodes=total_episodes, store_media_prefix=record_video_prefix, verbose=True, return_success_rate=True)

    print(f"Average rewards per agent:\n {avg_agent}")
    print(f"Average rewards per model:\n {avg_model}")

    print(f"Success rate: {success_rate:.1%} ({round(success_rate * total_episodes)}/{total_episodes} episodes)")
