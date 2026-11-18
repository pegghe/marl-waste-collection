from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from masb3 import BaseMAEnv

try:
    from pettingzoo.utils.env import ParallelEnv
except ImportError as exc:
    ParallelEnv = object
    _PETTINGZOO_IMPORT_ERROR = exc
else:
    _PETTINGZOO_IMPORT_ERROR = None


class BaseMAEnvParallelWrapper(ParallelEnv):
    """Adapt a BaseMAEnv instance to the PettingZoo parallel API."""

    metadata = {"name": "base_ma_env_parallel_wrapper_v0"}

    def __init__(self, env: "BaseMAEnv"):
        if _PETTINGZOO_IMPORT_ERROR is not None:
            raise ImportError(
                "BaseMAEnvParallelWrapper requires PettingZoo. "
                "Install it with `pip install pettingzoo`."
            ) from _PETTINGZOO_IMPORT_ERROR

        self.env = env
        self.possible_agents = list(env.agents.keys())
        self.agent_name_mapping = {
            agent_id: index
            for index, agent_id in enumerate(self.possible_agents)
        }
        self.agents = []
        self.observation_spaces = {
            agent_id: agent_info.observation_space
            for agent_id, agent_info in env.agents.items()
        }
        self.action_spaces = {
            agent_id: agent_info.action_space
            for agent_id, agent_info in env.agents.items()
        }

        env_metadata = getattr(env, "metadata", None)
        if isinstance(env_metadata, Mapping):
            self.metadata = {**self.metadata, **env_metadata}

    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    @property
    def unwrapped(self):
        return self.env

    @property
    def render_mode(self):
        return getattr(self.env, "render_mode", None)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        observations, infos = self.env.reset(seed=seed)
        self.agents = list(self.possible_agents)
        return (
            self._filter_agents(observations, self.agents),
            self._normalize_infos(infos, self.agents),
        )

    def step(self, actions: dict[str, Any]):
        if not self.agents:
            return {}, {}, {}, {}, {}

        unknown_agents = set(actions) - set(self.agents)
        if unknown_agents:
            raise ValueError(f"Received actions for inactive or unknown agents: {sorted(unknown_agents)}")

        missing_agents = set(self.agents) - set(actions)
        if missing_agents:
            raise ValueError(f"Missing actions for active agents: {sorted(missing_agents)}")

        observations, rewards, terminated, truncated, infos = self.env.step_all(actions)
        terminations = self._normalize_done(terminated, self.agents)
        truncations = self._normalize_done(truncated, self.agents)
        rewards = self._filter_agents(rewards, self.agents, default=0.0)
        infos = self._normalize_infos(infos, self.agents)

        returned_agents = list(self.agents)
        self.agents = [
            agent_id
            for agent_id in self.agents
            if not terminations[agent_id] and not truncations[agent_id]
        ]

        return (
            self._filter_agents(observations, returned_agents),
            rewards,
            terminations,
            truncations,
            infos,
        )

    def render(self):
        render = getattr(self.env, "render", None)
        if render is None:
            return None
        return render()

    def close(self):
        self.env.close()

    def state(self):
        state = getattr(self.env, "state", None)
        if state is None:
            raise NotImplementedError("The wrapped BaseMAEnv does not expose a state() method.")
        return state()

    @staticmethod
    def _filter_agents(values: Mapping[str, Any], agent_ids: list[str], default: Any = None):
        if not isinstance(values, Mapping):
            raise TypeError("Expected a mapping keyed by agent id.")
        return {
            agent_id: values.get(agent_id, default)
            for agent_id in agent_ids
        }

    @staticmethod
    def _normalize_done(value: bool | Mapping[str, bool], agent_ids: list[str]):
        if isinstance(value, Mapping):
            return {
                agent_id: bool(value.get(agent_id, False))
                for agent_id in agent_ids
            }
        return {
            agent_id: bool(value)
            for agent_id in agent_ids
        }

    @staticmethod
    def _normalize_infos(infos: Mapping[str, Any] | None, agent_ids: list[str]):
        if infos is None:
            infos = {}

        if not isinstance(infos, Mapping):
            raise TypeError("Expected infos to be a mapping or None.")

        if all(agent_id in infos and isinstance(infos[agent_id], Mapping) for agent_id in agent_ids):
            return {
                agent_id: dict(infos[agent_id])
                for agent_id in agent_ids
            }

        global_info = dict(infos)
        return {
            agent_id: dict(global_info)
            for agent_id in agent_ids
        }


def parallel_env(env: "BaseMAEnv") -> BaseMAEnvParallelWrapper:
    return BaseMAEnvParallelWrapper(env)


__all__ = ["BaseMAEnvParallelWrapper", "parallel_env"]
