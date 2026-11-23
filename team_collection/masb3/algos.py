"""Algorithm backend helpers for SB3-compatible trainers."""

from stable_baselines3 import DDPG as SB3DDPG
from stable_baselines3 import DQN as SB3DQN
from stable_baselines3 import PPO as SB3PPO
from stable_baselines3 import SAC as SB3SAC
from stable_baselines3 import TD3 as SB3TD3
try:
    from sb3_contrib import RecurrentPPO
except ModuleNotFoundError as exc:
    if exc.name != "sb3_contrib":
        raise
    RecurrentPPO = None

try:
    from sbx import CrossQ
    from sbx import DDPG as SBXDDPG
    from sbx import DQN as SBXDQN
    from sbx import PPO as SBXPPO
    from sbx import SAC as SBXSAC
    from sbx import TD3 as SBXTD3
    from sbx import TQC
except ImportError:
    CrossQ = None
    SBXDDPG = None
    SBXDQN = None
    SBXPPO = None
    SBXSAC = None
    SBXTD3 = None
    TQC = None


SB3_ALGOS = {
    "PPO": SB3PPO,
    "SAC": SB3SAC,
    "TD3": SB3TD3,
    "DDPG": SB3DDPG,
    "DQN": SB3DQN,
    "RecurrentPPO": RecurrentPPO,
}

SBX_ALGOS = {
    "PPO": SBXPPO,
    "SAC": SBXSAC,
    "TD3": SBXTD3,
    "DDPG": SBXDDPG,
    "DQN": SBXDQN,
    "TQC": TQC,
    "CrossQ": CrossQ,
}

ALGO_BACKENDS = {
    "sb3": SB3_ALGOS,
    "sbx": SBX_ALGOS,
}

AVAILABLE_ALGO_NAMES = sorted(set(SB3_ALGOS) | set(SBX_ALGOS))
OFF_POLICY_ALGO_NAMES = {"SAC", "TD3", "DDPG", "DQN", "TQC", "CrossQ"}


def normalize_backend(backend):
    backend = backend.lower()
    if backend not in ALGO_BACKENDS:
        raise ValueError(f"Unknown algorithm backend '{backend}'. Expected one of: {sorted(ALGO_BACKENDS)}.")
    return backend


def get_algo(backend, name):
    """Return an algorithm class for a backend/name pair."""
    backend = normalize_backend(backend)
    algos = ALGO_BACKENDS[backend]
    if name not in algos:
        raise ValueError(f"Unknown algorithm '{name}'. Available names: {AVAILABLE_ALGO_NAMES}.")

    algo = algos[name]
    if algo is None:
        if backend == "sbx":
            raise ImportError("SBX is not installed. Install it with `pip install sbx-rl`.")
        if name == "RecurrentPPO":
            raise ImportError("RecurrentPPO requires sb3-contrib. Install it with `python -m pip install 'sb3-contrib>=2.7,<3'`.")
        raise ImportError(f"Algorithm '{name}' for backend '{backend}' is unavailable.")
    return algo


def get_algo_name(algo_or_model):
    """Return the canonical algorithm name for a class or model instance."""
    algo_class = algo_or_model if isinstance(algo_or_model, type) else algo_or_model.__class__
    for algos in ALGO_BACKENDS.values():
        for name, candidate in algos.items():
            if candidate is algo_class:
                return name
    return algo_class.__name__


def get_algo_backend(algo_or_model):
    """Return the backend name for a class/model, or None when it is unknown."""
    algo_class = algo_or_model if isinstance(algo_or_model, type) else algo_or_model.__class__
    for backend, algos in ALGO_BACKENDS.items():
        for candidate in algos.values():
            if candidate is algo_class:
                return backend
    module = getattr(algo_class, "__module__", "")
    if module.startswith("sbx"):
        return "sbx"
    if module.startswith("stable_baselines3") or module.startswith("sb3_contrib"):
        return "sb3"
    return None


def is_algo(algo_or_model, name):
    return get_algo_name(algo_or_model) == name


def is_off_policy_algo(algo_or_model):
    return get_algo_name(algo_or_model) in OFF_POLICY_ALGO_NAMES


def supports_replay_buffer(model):
    return hasattr(model, "save_replay_buffer") and hasattr(model, "load_replay_buffer")
