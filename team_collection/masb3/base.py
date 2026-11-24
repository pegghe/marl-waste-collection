from typing_extensions import final

from stable_baselines3.common.vec_env import VecEnv
from collections import defaultdict
import numpy as np
import random
from copy import deepcopy
from masb3.algos import get_algo_backend

class AgentInfo():
    def __init__(self, agent_id, model_name, observation_space, action_space) -> None:
        super().__init__()
        self.agent_id = agent_id
        self.model_name = model_name
        self.model = None
        self.frozen_policy = None

        self.observation_space = observation_space
        self.action_space = action_space

    def set_model(self, model):
        self.model = model

    def predict(self, obs, deterministic=True):
        if self.frozen_policy is not None:
            return self.frozen_policy.predict(obs, deterministic=deterministic)
        return self.model.predict(obs, deterministic=deterministic)


class BaseMAEnv():

    def __init__(self):
        self.agents = {}
        self.previous_observation = {}

    @final
    def register_agent(self, agent_id, observation_space, action_space, model_name=None):
        if model_name is None:
            model_name = agent_id
        # Create the agent
        agent_info = AgentInfo(agent_id, model_name, observation_space, action_space)
        # Add the agent and model name to the dictionary
        self.agents[agent_id] = agent_info

    @final
    def set_agent_models(self, models):
        """
        Sets the models for all agents.

        Parameters:
        - models (dict): A dictionary where keys are the model identifiers and values are the models to be set.
        """
        for agent_id, agent_info in self.agents.items():
            model_name = agent_info.model_name
            if model_name in models:
                agent_info.set_model(models[model_name])
            else:
                raise ValueError(f"Model for agent_id '{agent_id}' is not provided in the models dictionary.")

    @final
    def step_all(self, agent_actions):
        # Stage every agent action before advancing the shared simulation.
        # Subclasses should apply physics only in sync_wait_for_actions_completion().
        for agent_id, action in agent_actions.items():
            self.step_agent(agent_id, action)
        
        self.sync_wait_for_actions_completion()

        obs, rewards, terminated, truncated, info = self.get_state()

        return obs, rewards, terminated, truncated, info

    @final
    def get_state(self):
        # Evaluate the state of the environment, part of this informaton may be used to get observations
        rewards, terminated, truncated, infos = self.evaluate_env_state()

        # Get the observations for all agents. Subclasses may override the
        # collective operation when observations require shared preparation.
        obs = self.get_observations()

        self.previous_observation = obs # Required for the multi-agent step process, we need to reuse the previous observation
        return obs, rewards, terminated, truncated, infos

    # Functions that may be redefined by the subclass if required

    def get_observations(self):
        return {
            agent_id: self.get_observation(agent_id)
            for agent_id in self.agents
        }

    def close(self):
        # Closes the environment
        pass

    # Functions to be implemented by the subclass

    def step_agent(self, agent_id, action):
        # Must be implemented in the subclass
        # Executes the action for the agent_id
        raise NotImplementedError
    
    def get_observation(self, agent_id):
        # Must be implemented in the subclass
        # Returns the observation for the agent_id
        raise NotImplementedError

    def sync_wait_for_actions_completion(self):
        # Must be implemented, even if it is just a 'pass' if no synchronization is needed
        raise NotImplementedError

    def evaluate_env_state(self):
        # For the current state of the environment, it must return rewards, terminated, truncated, infos
        raise NotImplementedError

    def reset(self, seed=None):
        # Must return obs, info
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        

class TimeLimitMAEnv:
    
    def __init__(self, env:BaseMAEnv, max_episode_steps=None) -> None:
        self.env = env
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

    def __getattr__(self, name):
        # Delegate attribute and method access to self.env
        return getattr(self.env, name)
        
    def step_all(self, agent_actions):
        obs, rewards, terminated, truncated, info = self.env.step_all(agent_actions)
        self.current_step += 1

        if self.max_episode_steps is not None and self.current_step >= self.max_episode_steps:
            truncated = True

        return obs, rewards, terminated, truncated, info

    def reset(self, seed=None):
        self.current_step = 0
        return self.env.reset(seed)


class MultiAgentSharedVecEnv(VecEnv):
    def __init__(self, shared_env, learning_agent_ids, policy_cloning_frequency=-1):
        self.shared_env = shared_env
        self.learning_agent_ids = learning_agent_ids
        self.num_learning_agents = len(learning_agent_ids)
        self.policy_cloning_frequency = policy_cloning_frequency
        self.num_episodes_completed = 0

        # Assume homogeneous spaces, take the first agent's spaces
        sample_agent = shared_env.agents[learning_agent_ids[0]]
        observation_space = sample_agent.observation_space
        action_space = sample_agent.action_space

        super().__init__(
            num_envs=self.num_learning_agents,
            observation_space=observation_space,
            action_space=action_space
        )

        self.actions = None

    @property
    def agents(self):
        return self.shared_env.agents

    def set_agent_models(self, models):
        return self.shared_env.set_agent_models(models)

    @staticmethod
    def _batch_observations(observations):
        sample_observation = observations[0]
        if isinstance(sample_observation, dict):
            return {
                key: MultiAgentSharedVecEnv._batch_observations([obs[key] for obs in observations])
                for key in sample_observation.keys()
            }
        if isinstance(sample_observation, tuple):
            return tuple(
                MultiAgentSharedVecEnv._batch_observations([obs[index] for obs in observations])
                for index in range(len(sample_observation))
            )
        return np.stack(observations)

    def reset(self, seed=None, options=None):
        obs, info = self.shared_env.reset(seed=seed)
        obs_arr = [obs[agent_id] for agent_id in self.learning_agent_ids]

        # Every policy_cloning_frequency episodes copy the policy of learning
        # agents into frozen policies used by matching non-learning agents.
        # If policy_cloning_frequency is -1, non-learning agents use the live
        # shared model instead.
        for agent_id in self.learning_agent_ids:
            self.shared_env.agents[agent_id].frozen_policy = None

        if self.policy_cloning_frequency != -1 and self.num_episodes_completed % self.policy_cloning_frequency == 0:
            source_agent_id = random.choice(self.learning_agent_ids)
            source_agent_info = self.shared_env.agents[source_agent_id]
            if get_algo_backend(source_agent_info.model) == "sbx":
                raise ValueError("Policy cloning is not supported for SBX models yet. Use policy_cloning_frequency=-1.")
            learning_agent_policy = source_agent_info.model.policy
            learning_model_name = source_agent_info.model_name
            frozen_policy = deepcopy(learning_agent_policy)
            for agent_id, agent_info in self.shared_env.agents.items():
                if agent_id in self.learning_agent_ids:
                    continue
                if agent_info.model_name != learning_model_name:
                    continue
                agent_info.frozen_policy = frozen_policy
        elif self.policy_cloning_frequency == -1:
            for agent_id, agent_info in self.shared_env.agents.items():
                if agent_id in self.learning_agent_ids:
                    continue
                agent_info.frozen_policy = None

        self.num_episodes_completed += 1
        return np.array(obs_arr)

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        agent_actions = {}

        # Collect actions for learning agents (from algorithm)
        for agent_id, action in zip(self.learning_agent_ids, self.actions):
            agent_actions[agent_id] = action

        # Predict actions for the other agents in batches by shared policy/model.
        prediction_groups = defaultdict(list)
        for agent_id, agent_info in self.shared_env.agents.items():
            if agent_id in self.learning_agent_ids:
                continue

            predictor = agent_info.frozen_policy if agent_info.frozen_policy is not None else agent_info.model
            obs = self.shared_env.previous_observation[agent_id]
            prediction_groups[id(predictor)].append((agent_id, predictor, obs))

        for group in prediction_groups.values():
            agent_ids = [agent_id for agent_id, _, _ in group]
            predictor = group[0][1]
            obs_batch = self._batch_observations([obs for _, _, obs in group])
            actions, _ = predictor.predict(obs_batch, deterministic=True)

            for agent_id, action in zip(agent_ids, actions):
                agent_actions[agent_id] = action

        # Step all agents together
        obs, rewards, terminated, truncated, infos = self.shared_env.step_all(agent_actions)
        episode_done = terminated or truncated

        obs_arr, rewards_arr, dones_arr, infos_arr = [], [], [], []

        # First store the current observations (before reset)
        for agent_id in self.learning_agent_ids:
            obs_arr.append(obs[agent_id])
            rewards_arr.append(rewards[agent_id])
            dones_arr.append(episode_done)

            info = {}
            if episode_done:
                if "is_success" in infos:
                    info["is_success"] = bool(infos["is_success"])
                info["terminal_observation"] = obs[agent_id]
                # SB3 only bootstraps the value at episode end when this key is
                # set: a time-limit truncation still has a meaningful future,
                # unlike a true termination, so the value function should not
                # be trained as if the episode's last state were absorbing.
                if truncated and not terminated:
                    info["TimeLimit.truncated"] = True
            infos_arr.append(info)

        # After terminal observation is recorded, reset and update obs
        if episode_done:
            new_obs = self.reset()
            obs_arr = new_obs

        return (
            np.array(obs_arr),
            np.array(rewards_arr, dtype=np.float32),
            np.array(dones_arr, dtype=np.bool_),
            infos_arr,
        )

    def close(self):
        self.shared_env.close()

    def get_attr(self, attr_name, indices=None):
        if attr_name == "render_mode":
            return [None] * self.num_envs
        raise NotImplementedError(f"get_attr('{attr_name}') is not supported.")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("set_attr is not supported for this wrapper.")

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError("env_method is not supported for this wrapper.")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
    
