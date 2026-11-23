"""Hyperparameter presets used by the training experiments."""

import torch.nn as nn

from masb3.algos import get_algo_backend, get_algo_name, normalize_backend


def get_default_PPO_params(num_learning_agents, seed=0, policy="MlpPolicy", verbose=1, tensorboard_log="./logs", backend="sb3"):
    """Return basic PPO hyperparameters scaled to the number of learning agents."""
    normalize_backend(backend)
    return {
        'policy': policy,
        'batch_size': 64 * num_learning_agents,
        'seed': seed,
        'verbose': verbose,
        'tensorboard_log': tensorboard_log,
    }


def get_comparative_PPO_params(num_learning_agents, seed=0, policy="MlpPolicy", verbose=1, tensorboard_log="./logs", backend="sb3"):
    """Return PPO hyperparameters aligned with the TorchRL IPPO/MAPPO defaults."""
    backend = normalize_backend(backend)
    policy_kwargs = {
        'net_arch': [256, 256],
    }
    if backend == "sb3":
        policy_kwargs['activation_fn'] = nn.ReLU

    params = {
        'policy': policy,
        'seed': seed,
        'verbose': verbose,
        'policy_kwargs': policy_kwargs,
        'learning_rate': 3e-4,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_range': 0.2,
        'ent_coef': 0.0,
        'vf_coef': 0.5,
        'n_steps': 1000,
        'batch_size': 64 * num_learning_agents,
        'n_epochs': 10,
        'max_grad_norm': 0.5,
        'tensorboard_log': tensorboard_log,
    }

    if backend == "sb3":
        params['use_sde'] = False

    return params


def get_default_off_policy_params(num_learning_agents, seed=0, policy="MlpPolicy", verbose=1, tensorboard_log="./logs", backend="sb3"):
    """Return generic off-policy hyperparameters scaled to the number of learning agents."""
    normalize_backend(backend)
    return {
        'policy': policy,
        'seed': seed,
        'verbose': verbose,
        'gradient_steps': min(num_learning_agents, 512),
        'batch_size': 512 if num_learning_agents >= 8 else 256,
        'learning_starts': max(5_000, 1_000 * num_learning_agents),
        'buffer_size': max(1_000_000, min(5_000_000, 20_000 * num_learning_agents)),
        'tensorboard_log': tensorboard_log,
    }


def get_default_SAC_params(num_learning_agents, seed=0, policy="MlpPolicy", verbose=1, tensorboard_log="./logs", backend="sb3"):
    """Return basic SAC hyperparameters scaled to the number of learning agents."""
    backend = normalize_backend(backend)
    params = get_default_off_policy_params(
        num_learning_agents=num_learning_agents,
        seed=seed,
        policy=policy,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
        backend=backend,
    )
    if backend == "sb3":
        params['policy_kwargs'] = {'use_sde': False}
    return params


def get_default_params(algo_class, num_learning_agents, backend=None, **kwargs):
    """Return default hyperparameters for the given algorithm class, scaled to the number of learning agents."""
    if backend is None:
        backend = get_algo_backend(algo_class) or "sb3"
    backend = normalize_backend(backend)
    algo_name = get_algo_name(algo_class)

    if algo_name in {"PPO", "RecurrentPPO"}:
        return get_default_PPO_params(num_learning_agents=num_learning_agents, backend=backend, **kwargs)
    elif algo_name in {"SAC", "TQC", "CrossQ"}:
        return get_default_SAC_params(num_learning_agents=num_learning_agents, backend=backend, **kwargs)
    elif algo_name in {"TD3", "DDPG", "DQN"}:
        return get_default_off_policy_params(num_learning_agents=num_learning_agents, backend=backend, **kwargs)
    else:
        raise ValueError(f"No default parameters defined for algorithm class {algo_class}")
