from masb3 import BaseMAEnv, AgentInfo
import tempfile
import os
import time
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
from stable_baselines3.common.vec_env import VecMonitor
from masb3.algos import supports_replay_buffer
from masb3.base import MultiAgentSharedVecEnv
import random
import imageio
from collections import defaultdict, deque
    
class EpisodeSuccessCallback(BaseCallback):
    """Log success over the last 100 completed shared-world episodes."""

    def __init__(self):
        super().__init__()
        self.successes = deque(maxlen=100)

    def _on_step(self) -> bool:
        # All vector slots are agents in the same world and finish together.
        # Count the episode once, rather than once per learning agent.
        for done, info in zip(self.locals.get("dones", ()), self.locals.get("infos", ())):
            if done and "is_success" in info:
                self.successes.append(float(info["is_success"]))
                break
        if self.successes:
            self.logger.record("rollout/ep_success_mean", sum(self.successes) / len(self.successes))
        return True


class TimeLimitCallback(BaseCallback):
    def __init__(self, max_duration_seconds: int, verbose=0):
        super().__init__(verbose)
        self.max_duration_seconds = max_duration_seconds
        self.start_time = None

    def _on_training_start(self) -> None:
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if time.time() - self.start_time > self.max_duration_seconds:
            if self.verbose:
                print(f"⏱️ Fin del entrenamiento tras {self.max_duration_seconds} segundos.")
            return False
        return True
    
def create_temp_model_filenames(models):
    temp_model_files = {}
    for model_name, model in models.items():
        temp_file = tempfile.NamedTemporaryFile(mode='w+b', delete=True)
        temp_model_files[model_name] = temp_file.name
    return temp_model_files

def save_temp_model(model, model_name, temp_model_filenames):
    temp_file = temp_model_filenames[model_name]
    model.save(temp_file)
    if supports_replay_buffer(model):
        model.save_replay_buffer(temp_file + ".pkl")


def load_temp_model(model_name, agent_env_map, model_algo_map, temp_model_filenames):
    env = agent_env_map[model_name]
    algo = model_algo_map[model_name][0]
    algo_params = model_algo_map[model_name][1]
    temp_file = temp_model_filenames[model_name]
    model = algo.load(temp_file, env=env, **algo_params)
    if supports_replay_buffer(model):
        model.load_replay_buffer(temp_file + ".pkl")
    return model

def load_temp_models(agent_env_map, model_algo_map, temp_model_filenames):
    models = {}
    for model_name, env in agent_env_map.items():
        algo = model_algo_map[model_name][0]
        algo_params = model_algo_map[model_name][1]
        temp_file = temp_model_filenames[model_name]
        model = algo.load(temp_file, env=env, **algo_params)
        models[model_name] = model
        if supports_replay_buffer(model):
            model.load_replay_buffer(temp_file + ".pkl")
    return models

def save_temp_models(models, temp_model_files):
    for model_name, model in models.items():
        temp_file = temp_model_files[model_name]
        model.save(temp_file)
        if supports_replay_buffer(model):
            model.save_replay_buffer(temp_file + ".pkl")

def delete_temp_model_files(temp_model_files):
    for temp_file in temp_model_files.values():
        if os.path.exists(temp_file):
            os.remove(temp_file)

def ma_train_vec(ma_env, model_algo_map, models_to_train='__all__', models_to_load=None,
            num_learning_agents = 1, learning_agent_ids_map=None,
            total_timesteps_per_model=10_000, training_iterations=2, tb_log_suffix="", policy_cloning_frequency=-1):

        """
        Convenience wrapper to train models using VecEnv instances per model.
        learning_agent_ids_map can be provided as {model_name: [agent_ids]} to explicitly control which
        agents are exposed to each learner. Otherwise, a random subset of size num_learning_agents is
        sampled per model_name.
        """

        if learning_agent_ids_map is None:
            agents_per_model = defaultdict(list)
            for agent_id, agent_info in ma_env.agents.items():
                agents_per_model[agent_info.model_name].append(agent_id)

            learning_agent_ids_map = {}
            for model_name, agent_ids in agents_per_model.items():
                if not agent_ids:
                    continue
                k = min(num_learning_agents, len(agent_ids))
                if k <= 0:
                    raise ValueError(f"No learning agents requested for model '{model_name}'.")
                """if k == len(agent_ids):
                    selected = list(agent_ids)
                else:
                    selected = random.sample(agent_ids, k)
                """
                # Even when k == len(agent_ids), we still want to shuffle the agents to avoid any bias from the ordering of agent ids
                # Since we use Python random is not deterministic (unlike np.random), we can just shuffle the list and take the first k elements to get a random subset without replacement
                selected = random.sample(agent_ids, k)
                learning_agent_ids_map[model_name] = selected

        missing_models = [model_name for model_name in model_algo_map.keys() if model_name not in learning_agent_ids_map]
        if missing_models:
            raise ValueError(f"learning_agent_ids_map is missing agent ids for models: {missing_models}")

        agent_env_map = {}
        for model_name, learning_agents in learning_agent_ids_map.items():
            if len(learning_agents) == 0:
                raise ValueError(f"No learning agents provided for model '{model_name}'.")
            vec_env = MultiAgentSharedVecEnv(ma_env, learning_agents, policy_cloning_frequency=policy_cloning_frequency)
            vec_env = VecMonitor(vec_env)
            agent_env_map[model_name] = vec_env

        # Train the agents using per-model vec envs
        return ma_train(ma_env=ma_env, agent_env_map=agent_env_map, model_algo_map=model_algo_map,
             models_to_train=models_to_train, models_to_load=models_to_load,
             total_timesteps_per_model=total_timesteps_per_model,
             training_iterations=training_iterations, tb_log_suffix=tb_log_suffix)


def ma_train(ma_env, model_algo_map, models_to_train='__all__', models_to_load=None,
             agent_env_map=None,
             total_timesteps_per_model=10_000, training_iterations=2, tb_log_suffix=""):        
        """
        Trains multiple agents in a multi-agent environment using different models and algorithms.
        Args:
            ma_env (MultiAgentEnv): The multi-agent environment.
            model_algo_map (dict): A dictionary mapping agent names to tuples of (algorithm, algorithm_params).
            agent_env_map (dict, optional): Mapping from model_name to the VecEnv that should be
                used to train that model. Defaults to using ma_env for every model (homogeneous case).
            models_to_train (list or str, optional): The list of model names to train. Defaults to '__all__'.
            models_to_load (dict, optional): A dictionary mapping model names to pre-trained models to load based on their path. Defaults to None.
            total_timesteps_per_model (int, optional): The total number of timesteps to train each model. Defaults to 10_000.
            training_iterations (int, optional): The number of training iterations. Defaults to 2.
            tb_log_suffix (str, optional): The suffix to append to the TensorBoard log name. Defaults to "".
        Returns:
            dict: A dictionary mapping agent names to trained models.
        """

        if agent_env_map is None:
            agent_env_map = {}
            for agent_info in ma_env.agents.values():
                model_name = agent_info.model_name
                if model_name not in agent_env_map:
                    agent_env_map[model_name] = ma_env

        missing_envs = [model_name for model_name in model_algo_map.keys() if model_name not in agent_env_map]
        if missing_envs:
            raise ValueError(f"No VecEnv provided for models: {missing_envs}")

        # Create agent models, either from scratch or load pre-trained models
        models = {}
        for model_name, env in agent_env_map.items():
            algo = model_algo_map[model_name][0]
            algo_params = model_algo_map[model_name][1]
            if models_to_load is not None and model_name in models_to_load:
                model = algo.load(models_to_load[model_name], env=env, **algo_params)
                if supports_replay_buffer(model):
                    model.load_replay_buffer(models_to_load[model_name] + ".pkl")
            else:
                model = algo(env=env, **algo_params)
            models[model_name] = model

        previous_model_filenames = create_temp_model_filenames(models)
        save_temp_models(models, previous_model_filenames)

        trained_model_filenames = create_temp_model_filenames(models)

        ma_env.set_agent_models(models=models)

        steps_per_iteration = total_timesteps_per_model // training_iterations
       
        if models_to_load is None or len(models_to_load) == 0:
            reset_timesteps = True
        else:
            reset_timesteps = False

        if models_to_train == '__all__':
            models_to_train = list(models.keys())


        for i in range(training_iterations):
            print(f"Training iteration {i+1} of {training_iterations}...")
            for model_name, model in models.items():
                if model_name in models_to_train:
                    algo_name = model.__class__.__name__
                    checkpoint_callback = CheckpointCallback(save_freq=50_000, save_path=f"./checkpoints/{model_name}_{algo_name}_{tb_log_suffix}")
                    time_limit_callback = TimeLimitCallback(max_duration_seconds=60*120)  # 2 hour limit
                    #callback = CallbackList([time_limit_callback, checkpoint_callback])
                    callback = CallbackList([checkpoint_callback, EpisodeSuccessCallback()])
                    print(f"Training {model_name} with {algo_name}...")
                    model.learn(total_timesteps=steps_per_iteration, callback=callback, progress_bar=True, reset_num_timesteps=reset_timesteps, tb_log_name=f"{model_name}_{algo_name}_{tb_log_suffix}", log_interval=1)
                    
                # Save the model (trained or not) to a temporary file
                save_temp_model(model, model_name, trained_model_filenames)
                # Reload the previous model
                models[model_name] = load_temp_model(model_name, agent_env_map, model_algo_map, previous_model_filenames)
                # Reassign the models
                ma_env.set_agent_models(models=models)

            reset_timesteps = False # To avoid resetting the timesteps after the first iteration
            
            # Load the models (trained or not) back into the environment
            models = load_temp_models(agent_env_map, model_algo_map, trained_model_filenames)
            ma_env.set_agent_models(models=models)
            # Save the models as the previous models
            save_temp_models(models, previous_model_filenames)

        delete_temp_model_files(previous_model_filenames)
        delete_temp_model_files(trained_model_filenames)

        return models

def ma_evaluate(ma_env, models, total_episodes=100, store_media_prefix=None, save_frame_steps=0, video_fps=None, verbose=False, return_success_rate=False):
    """
    Evaluates the performance of multiple agents in a multi-agent environment using the given models.
    Args:
        ma_env (MultiAgentEnv): The multi-agent environment to evaluate the agents in.
        models (dict): A dictionary mapping model names to their corresponding models.
        total_episodes (int, optional): The total number of episodes to run the evaluation. Defaults to 100.
        record_video_prefix (str, optional): The prefix of the name of the recorded videos of the evaluation. If None, no video is recorded. Defaults to None.
        return_success_rate (bool): Also return the fraction of successful episodes when True.
        video_fps (int, optional): Playback FPS used when encoding evaluation videos. If None, the environment render FPS is used.
    Returns:
        tuple: A tuple containing two dictionaries:
            - average_reward_agent: A dictionary mapping agent ids to their average rewards across all episodes.
            - average_reward_per_model: A dictionary mapping model names to their average rewards across all episodes.
    """
    successful_episodes = 0
    list_episodes_rewards = {agent_id: [] for agent_id in ma_env.agents.keys()}
    agentid_modelname_map = {agent_id: agent_info.model_name for agent_id, agent_info in ma_env.agents.items()}

    for episode_idx in range(total_episodes):
        obs, info = ma_env.reset()
        terminated = False
        truncated = False
        episode_rewards = {agent_id: 0 for agent_id in obs.keys()}

        generate_video = store_media_prefix and save_frame_steps == 0 # Video recording
        generate_frames = store_media_prefix and save_frame_steps > 0 # Frame saving

        if generate_video:
            fps = video_fps if video_fps is not None else ma_env.metadata.get("render_fps", 20)
            video_filename = f"./media/videos/{store_media_prefix}_{episode_idx+1}.mp4"
            writer = imageio.get_writer(video_filename, fps=fps)
            frame = ma_env.render()
            writer.append_data(frame)
        if generate_frames:
            frame_dir = f"./media/frames/{store_media_prefix}"
            os.makedirs(frame_dir, exist_ok=True)
            frame = ma_env.render()
            frame_filename = f"{frame_dir}/frame_0.png"
            imageio.imwrite(frame_filename, frame)

        current_step = 1

        while not terminated and not truncated:
            print(f"\rStep {current_step}", end="", flush=True)
            actions = {}
            # Group observations by model to minimize the number of calls to model.predict()
            obs_groups = defaultdict(list)
            for agent_id, agent_obs in obs.items():
                model_id = agentid_modelname_map[agent_id]
                obs_groups[model_id].append((agent_id, agent_obs))

            # For each model, predict the actions for all its agents in a batch and store them in the actions dictionary
            for model_id, group in obs_groups.items():
                agent_ids = [agent_id for agent_id, _ in group]
                obs_batch = MultiAgentSharedVecEnv._batch_observations([agent_obs for _, agent_obs in group])
                action_batch, _ = models[model_id].predict(obs_batch)
                for agent_id, action in zip(agent_ids, action_batch):
                    actions[agent_id] = action

            obs, rewards, terminated, truncated, infos = ma_env.step_all(actions)
            if generate_video:
                frame = ma_env.render()
                writer.append_data(frame)
            if generate_frames and current_step % save_frame_steps == 0:
                frame = ma_env.render()
                frame_filename = f"{frame_dir}/frame_{current_step}.png"
                imageio.imwrite(frame_filename, frame)
            # Update current episode rewards for each agent
            episode_rewards = {agent_id: episode_rewards[agent_id] + rewards[agent_id] for agent_id in rewards.keys()}

            current_step += 1

        if terminated or truncated:
            successful_episodes += int(bool(infos.get("is_success", False)))
            # Add the episode rewards to the list of rewards for each agent
            for agent_id, reward in episode_rewards.items():
                list_episodes_rewards[agent_id].append(reward)
            if verbose:
                formatted_episode_rewards = {k: round(float(v), 3) for k, v in episode_rewards.items()}
                print(f"Episode {episode_idx+1} completed. Rewards: {formatted_episode_rewards}")
            if generate_video:
                writer.close()

    # Calculate average reward per agent
    average_reward_agent = {agent_id: sum(rewards)/total_episodes for agent_id, rewards in list_episodes_rewards.items()}
    
    # Calculate average reward per model
    average_reward_per_model = {model_name: 0 for model_name in set(agentid_modelname_map.values())}
    # First aggregate the rewards per model
    for agent_id, model_name in agentid_modelname_map.items():
        average_reward_per_model[model_name] += average_reward_agent[agent_id]
    # Then divide by the number of agents per model
    for model_name in average_reward_per_model.keys():
        average_reward_per_model[model_name] /= len([agent_id for agent_id in agentid_modelname_map if agentid_modelname_map[agent_id] == model_name])

    if return_success_rate:
        return average_reward_agent, average_reward_per_model, successful_episodes / total_episodes
    return average_reward_agent, average_reward_per_model
