from __future__ import annotations
from typing import Any

import gymnasium as gym
from gymnasium.core import ObsType, ActType, SupportsFloat
from gymnasium.envs.mujoco import MujocoEnv
import mujoco
import numpy as np
import random
import os
import math
from collections import deque
from dataclasses import dataclass
from types import MethodType

from masb3 import AgentInfo, BaseMAEnv
from masb3_experiments.envs.mujoco_camera import ensure_camera_compatibility

@dataclass(frozen=True)
class TrailConfiguration:
    enabled: bool = False
    length: int = 200
    thickness: float = 3.0
    color: tuple[float, float, float, float] | tuple[float, float, float] | None = None

    @classmethod
    def from_value(cls, value: TrailConfiguration | dict[str, Any] | None) -> TrailConfiguration:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError("trail_config must be a TrailConfiguration, dict, or None")

    def rgba(self) -> np.ndarray | None:
        if self.color is None:
            return None

        color = np.asarray(self.color, dtype=np.float64)
        if color.shape == (3,):
            color = np.append(color, 1.0)
        if color.shape != (4,):
            raise ValueError("trail_config.color must be RGB or RGBA")
        return np.clip(color, 0.0, 1.0)

class BaseSwarmEnv(MujocoEnv, BaseMAEnv):

    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple",],
        "render_fps": 20
    }
    PREDEFINED_CAMERA_CONFIGS = {
        "default": {
            "distance": 2.0,
            "elevation": -25.0,
            "azimuth": 10.0,
            "lookat": [0.0, 0.0, 0.0],
        },
        "zenital": {
            "distance": 2.5,
            "elevation": -90.0,
            "azimuth": 0.0,
            "lookat": [0.0, 0.0, 0.0],
        },
        "close-up": {
            "distance": 1.0,
            "elevation": -15.0,
            "azimuth": 10.0,
            "lookat": [0.0, 0.0, 0.0],
        },
    }

    @classmethod
    def _resolve_camera_config(cls, camera_config):
        if camera_config is None:
            camera_config = "default"

        if isinstance(camera_config, str):
            if camera_config not in cls.PREDEFINED_CAMERA_CONFIGS:
                valid_names = ", ".join(sorted(cls.PREDEFINED_CAMERA_CONFIGS))
                raise ValueError(
                    f"Unknown camera_config {camera_config!r}. "
                    f"Expected one of: {valid_names}."
                )
            return {
                key: value.copy() if isinstance(value, list) else value
                for key, value in cls.PREDEFINED_CAMERA_CONFIGS[camera_config].items()
            }

        if isinstance(camera_config, dict):
            return camera_config

        raise TypeError("camera_config must be a dict, a predefined camera name, or None")
    
    # Overriden initialize_simulation function will use this XML string to create the model instead of model_path
    def _initialize_simulation(self,):
        """
        Initialize MuJoCo simulation data structures `mjModel` and `mjData`.
        """
        model = mujoco.MjModel.from_xml_string(self.xml_model) # This line is the difference
        model.vis.global_.offwidth = self.width
        model.vis.global_.offheight = self.height
        data = mujoco.MjData(model)
        return model, data

    def __init__(self, num_robots=2, agent_speed=0.5, agent_spawn_radius=1.0,
                 forward_only = True, nrays=5, span_angle_degrees=180,
                 individual_comm_items=0, env_comm_items=0, comm_learning=True,
                 obs_body_prefixes = [], seed=None, camera_config=None,
                 use_first_agent_camera: bool = False,
                 trail_config: TrailConfiguration | dict[str, Any] | None = None,
                 **kwargs):

        camera_config = self._resolve_camera_config(camera_config)

        if kwargs.get("render_mode") == "rgb_array":
            # Image and video quality settings
            # Normal
            #screen_width = 1920
            #screen_height = 1088
            # Squared
            screen_width = 1000
            screen_height = 1000
        else:
            screen_width = 800
            screen_height = 600

        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        else:
            self.np_random = np.random.default_rng(None)

        self.agent_spawn_radius = float(agent_spawn_radius)
        if self.agent_spawn_radius < 0:
            raise ValueError("agent_spawn_radius must be non-negative")

        self.use_first_agent_camera = use_first_agent_camera

        # Overriden initialize_simulation function will use this XML string to create the model instead of model_path 
        self.xml_model = self.generate_mujoco_xml(num_robots=num_robots)

        # Each robot contributes at least its body and direction-indicator
        # geometry to the visual scene. Gymnasium's default of 1,000 geoms is
        # therefore already exhausted by a 500-robot swarm before the floor,
        # hazards, target zone, or optional trail markers are added.
        #
        # Keep the small-environment default, but scale larger scenes with
        # enough headroom for task-specific and decorative geometries. Callers
        # can still provide max_geom explicitly when they need a different
        # rendering budget.
        kwargs.setdefault("max_geom", max(1_000, 4 * num_robots + 100))

        MujocoEnv.__init__(
            self,
            model_path=os.path.abspath(__file__), # Dummy value, not used, but it must be a valid path
            frame_skip=5,
            observation_space=None,
            default_camera_config=camera_config,
            width=screen_width,
            height=screen_height,
            **kwargs,
        )

        self.metadata = {
            "render_modes": [
                "human",
                "rgb_array",
                "depth_array",
                "rgbd_tuple",
            ],
            "render_fps": int(np.round(1.0 / self.dt)),
        }

        BaseMAEnv.__init__(self)

        self.nrays = nrays
        self.span_angle_degrees = span_angle_degrees
        self.individual_comm_items = individual_comm_items
        self.comm_learning = comm_learning
        self.env_comm_items = env_comm_items
        self.forward_only = forward_only
        self.obs_body_prefixes = obs_body_prefixes
        obs_num_bodies = len(obs_body_prefixes)
        
        for i in range(num_robots):
            # Observation space
            # Per every raycast: distance to body, then one-hot for each type of body and individual communication items
            # Then general communication items
            observation_space = gym.spaces.Box(
                low=np.array(([0] + [0]*obs_num_bodies + [-1] * self.individual_comm_items) * self.nrays + [-1] * self.env_comm_items, dtype=np.float32),
                high=np.array(([1] + [1]*obs_num_bodies + [1] * self.individual_comm_items) * self.nrays + [1] * self.env_comm_items, dtype=np.float32),
                shape=((1 + obs_num_bodies + self.individual_comm_items)*self.nrays + self.env_comm_items,))
            # Action space
            low_limit = 0 if self.forward_only else -1
            # Check if in comm is in the action space and should be learned
            if self.comm_learning:
                self.action_comm_items = self.individual_comm_items
            else:
                self.action_comm_items = 0
            action_space = gym.spaces.Box(
                low=np.array([low_limit]*2 + [-1] * self.action_comm_items, dtype=np.float32),
                high=np.array([+1]*(2+self.action_comm_items) , dtype=np.float32),
                shape=(2+self.action_comm_items,))
            
            self.register_agent(agent_id=f"agrobot_{i}",
                            observation_space=observation_space,
                            action_space=action_space,
                            model_name=f"robot"
                            )

        self.agent_speed = agent_speed

        self.robot_mujoco_body_ids = {}
        self.robot_indicator_mujoco_body_ids = {}
        self.robots_components_ids = {}
        self.raycast_rot_mats = {}
        self.raycast_ray_dirs_buf = {}
        self.raycast_geomids_buf = {}
        self.raycast_fractions_buf = {}
        self._raycast_geomgroup = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)  # Detect group 1

        for i in range(num_robots):
            # Get the ID of the robot
            robot_mujoco_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"robot_{i}")
            # Get the ID of the indicator
            robot_indicator_mujoco_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"direction_indicator_{i}")
            # Store the IDs
            self.robot_mujoco_body_ids[f"agrobot_{i}"] = robot_mujoco_body_id
            self.robot_indicator_mujoco_body_ids[robot_mujoco_body_id] = robot_indicator_mujoco_body_id

            # Get the IDs of the components
            idx_x = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot_{i}_slide_x")
            idx_y = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot_{i}_slide_y")
            idx_yaw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot_{i}_yaw")
            self.robots_components_ids[robot_mujoco_body_id] = (idx_x, idx_y, idx_yaw)
        
            # Precompute raycast structures
            self.setup_raycast(robot_mujoco_body_id, self.nrays, self.span_angle_degrees)

        # Precompute address arrays so all robots' movement can be advanced
        # per substep in one batch instead of a per-robot Python loop.
        self._setup_vectorized_movement()

        if self.use_first_agent_camera:
            self._camera_tracked_agent_id = next(iter(self.agents), None)
            if self._camera_tracked_agent_id is not None:
                self._camera_tracked_body_id = self.robot_mujoco_body_ids.get(self._camera_tracked_agent_id)
            else:
                self._camera_tracked_body_id = None
        else:
            self._camera_tracked_agent_id = None
            self._camera_tracked_body_id = None

        self.sim_steps_per_decission = 5
        self.active_movements = {}  # Track movements per object

        # Trail configuration
        self.trail_config = TrailConfiguration.from_value(trail_config)
        self.agent_trail_enabled = self.trail_config.enabled
        self.agent_trail_max_points = max(2, int(self.trail_config.length))
        self.agent_trail_render_max_segments = min(
            400,
            max(1, (self.agent_trail_max_points - 1) * max(1, len(self.robot_mujoco_body_ids))),
        )
        self.agent_trail_line_width = max(0.1, float(self.trail_config.thickness))
        self.agent_trail_color = self.trail_config.rgba()
        self.agent_trail_z = 0.015
        self.agent_trails = {
            robot_mujoco_body_id: deque(maxlen=self.agent_trail_max_points)
            for robot_mujoco_body_id in self.robot_mujoco_body_ids.values()
        }

        # Initialize the agents public communication message
        self.agent_comm_messages = {robot_mujoco_body_id: [0]*self.individual_comm_items for robot_mujoco_body_id in self.robot_mujoco_body_ids.values()}

    def _update_tracking_camera(self) -> None:
        if not self.use_first_agent_camera or self._camera_tracked_agent_id is None:
            return

        camera_pos_offset = np.array([-0.11, 0.0, 0.02], dtype=np.float64)
        camera_look_offset = np.array([0.8, 0.0, 0.1], dtype=np.float64)
        camera_yaw_offset_deg = 180.0
        camera_pitch_offset_deg = 0.0

        renderer = getattr(self, "mujoco_renderer", None)
        if renderer is None:
            return
        if self._camera_tracked_body_id is None:
            self._camera_tracked_body_id = self.robot_mujoco_body_ids.get(self._camera_tracked_agent_id)
        body_id = self._camera_tracked_body_id
        if body_id is None:
            return

        viewer = getattr(renderer, "viewer", None)
        if viewer is None or viewer.cam is None:
            return

        joint_ids = self.robots_components_ids.get(body_id)
        if joint_ids is None:
            return

        yaw_joint_id = joint_ids[2]
        yaw_addr = self.model.jnt_qposadr[yaw_joint_id]
        yaw_angle = float(self.data.qpos[yaw_addr])

        body_pos = self.data.xpos[body_id]
        cos_yaw = np.cos(yaw_angle)
        sin_yaw = np.sin(yaw_angle)

        def _transform_offset(local_offset: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    body_pos[0] + local_offset[0] * cos_yaw - local_offset[1] * sin_yaw,
                    body_pos[1] + local_offset[0] * sin_yaw + local_offset[1] * cos_yaw,
                    body_pos[2] + local_offset[2],
                ],
                dtype=np.float64,
            )

        lookat = _transform_offset(camera_look_offset)
        camera_pos = _transform_offset(camera_pos_offset)
        camera_offset = camera_pos - lookat
        distance = np.linalg.norm(camera_offset)
        if distance < 1e-8:
            return

        viewer.cam.trackbodyid = -1
        viewer.cam.lookat[:] = lookat
        viewer.cam.distance = distance
        viewer.cam.azimuth = (
            np.degrees(np.arctan2(camera_offset[1], camera_offset[0])) + camera_yaw_offset_deg
        )
        elevation = -np.degrees(np.arcsin(np.clip(camera_offset[2] / distance, -1.0, 1.0)))
        viewer.cam.elevation = elevation + camera_pitch_offset_deg

    def render(self):
        if self.render_mode == "human":
            viewer = self.mujoco_renderer._get_viewer("human")
            ensure_camera_compatibility(viewer)
        self._add_agent_trail_markers()
        frame = super().render()
        self._update_tracking_camera()
        return frame

    def do_simulation(self, ctrl, n_frames):
        value = super().do_simulation(ctrl, n_frames)
        self._record_agent_trail_positions()
        if self.render_mode == "human":
            self.render()
            if self.mujoco_renderer.viewer is not None and not self.mujoco_renderer.viewer._hide_menu:
                self.mujoco_renderer.viewer._hide_menu = True
        return value
        
    def get_observation(self, agent_id):
        this_robot_mujoco_id = self.robot_mujoco_body_ids[agent_id]
        detected_body_ids, normalized_distances = self.perform_raycast(this_robot_mujoco_id)
        obs_num_bodies = len(self.obs_body_prefixes)
        ray_obs = np.zeros((self.nrays, obs_num_bodies + 1 + self.individual_comm_items), dtype=np.float32)
        for i, detected_body_id in enumerate(detected_body_ids):
            if detected_body_id == -1:
                continue
            # If the detected body is a robot different from the agent's robot
            if detected_body_id != this_robot_mujoco_id:
                # Check if the object prefix is in the list
                for j, prefix in enumerate(self.obs_body_prefixes):
                    if mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, detected_body_id).startswith(prefix):
                        ray_obs[i][j] = 1
                ray_obs[i][obs_num_bodies] = normalized_distances[i]
                if self.individual_comm_items > 0:
                    ray_obs[i][obs_num_bodies+1:obs_num_bodies+1+self.individual_comm_items] = self.agent_comm_messages[detected_body_id] # Communication message from the agent
            # For debugging
            if False and detected_body_id != -1 and detected_body_id != this_robot_mujoco_id:
                body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, detected_body_id)
                print(f"Ray {i} from {agent_id} hit {body_name} at {normalized_distances[i]}")

        ray_obs = ray_obs.flatten()
        obs = ray_obs.copy()
        return obs

    def sync_wait_for_actions_completion(self):
        for _ in range(self.sim_steps_per_decission): #  simulation steps
            self.step_move_all()
            # Execute the simulation step for all elements
            self.do_simulation(self.data.ctrl, self.frame_skip)
        self._sync_active_movements()

    def evaluate_env_state(self):
        raise NotImplementedError

    def dissapear_body(self, body_id):
        body_qpos_addr = self.model.jnt_qposadr[self.model.body_jntadr[body_id]]
        self.data.qpos[body_qpos_addr:body_qpos_addr+3] = [0,0,-1000]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        obs, _, _, _, info = self.get_state()
        return obs, info

    def reset_model(self):
        self._reset_agent_trails()

        radius = self.agent_spawn_radius
        random_pos = lambda: (
            (lambda theta, d: (d * math.cos(theta), d * math.sin(theta)))
            (self.np_random.uniform(0, 2 * math.pi), radius * math.sqrt(self.np_random.uniform(0, 1)))
        )

        # Spawn the robots in random positions
        # As the joint is slide, the qpos is relative to the original location
        for robot_id in self.robot_mujoco_body_ids.values():
            robot_qpos_addr = self.model.jnt_qposadr[self.model.body_jntadr[robot_id]]
            yaw = self.np_random.uniform(-math.pi, math.pi)
            self.data.qpos[robot_qpos_addr:robot_qpos_addr+3] = [*random_pos(), yaw]

        # Necessary to call this function to update the positions before computation
        self.do_simulation(self.data.ctrl, self.frame_skip)

        # Reset the best distance
        for agent_id in self.agents:
            robot_mujoco_body_id = self.robot_mujoco_body_ids[agent_id]        
            self.setup_raycast(robot_mujoco_body_id, self.nrays, self.span_angle_degrees)

        # Initialize the agents public communication message
        self.agent_comm_messages = {robot_mujoco_body_id: [0]*self.individual_comm_items for robot_mujoco_body_id in self.robot_mujoco_body_ids.values()}

    def step_agent(self, agent_id:int, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        robot_mujoco_body_id = self.robot_mujoco_body_ids[agent_id]
        self.start_move(robot_mujoco_body_id, speed=action[0], rotation=action[1]/5)
        if self.comm_learning:
            self.agent_comm_messages[robot_mujoco_body_id] = action[2:2+self.action_comm_items] # To be displayed and used by other agents

    def setup_raycast(self, robot_mujoco_body_id, nrays, angle_covered_degrees):
        """Precomputes raycast structures (only called once)."""

        # Generate evenly spaced ray directions
        angles = np.linspace(-angle_covered_degrees / 2, angle_covered_degrees / 2, nrays)  # Spread symmetrically
        if nrays == 1:
            angles = [0]  # Single ray at angle 0

        rot_mats = np.zeros((nrays, 2, 2), dtype=np.float64)
        for i, angle in enumerate(angles):
            # Compute rotated direction using 2D rotation matrix (Z-axis rotation)
            rot_mats[i] = np.array([[np.cos(np.radians(angle)), -np.sin(np.radians(angle))],
                                [np.sin(np.radians(angle)), np.cos(np.radians(angle))]])

        # Store raycast structure
        self.raycast_rot_mats[robot_mujoco_body_id] = rot_mats
        # Preallocate per-robot scratch buffers so perform_raycast() doesn't
        # allocate fresh arrays on every call (called once per agent per step).
        self.raycast_ray_dirs_buf[robot_mujoco_body_id] = np.zeros((nrays, 3), dtype=np.float64)
        self.raycast_geomids_buf[robot_mujoco_body_id] = np.full(nrays, -1, dtype=np.int32)
        self.raycast_fractions_buf[robot_mujoco_body_id] = np.zeros(nrays, dtype=np.float64)

    def perform_raycast(self, robot_mujoco_body_id, ray_length=10):
        """Performs raycast using stored structures (called at every step).

        Note: mujoco.mj_multiRay casts multiple rays from a single common
        origin, so each robot still needs its own call (its rays start at a
        different position/orientation) -- calls can't be merged across
        robots. What we can avoid is per-call allocation and the per-ray
        Python loop, both done below via reused buffers and a batched
        rotation-matrix multiply.
        """

        nrays = self.nrays
        rot_mats = self.raycast_rot_mats[robot_mujoco_body_id]
        ray_dirs = self.raycast_ray_dirs_buf[robot_mujoco_body_id]
        geomids = self.raycast_geomids_buf[robot_mujoco_body_id]
        fractions = self.raycast_fractions_buf[robot_mujoco_body_id]
        geomids.fill(-1)
        fractions.fill(0.0)
        flg_static = 1 # Include static geoms
        bodyexclude = 0 # Exclude no bodies

        # Get robot position dynamically (it changes over time)
        robot_indicator_mujoco_body_id = self.robot_indicator_mujoco_body_ids[robot_mujoco_body_id]
        ray_start = np.array(self.data.xpos[robot_indicator_mujoco_body_id], dtype=np.float64)  # Updated position

        # Get robot position and orientation
        robot_indicator_mat = self.data.xmat[robot_indicator_mujoco_body_id].reshape(3, 3)  # Rotation matrix (3x3)

        # Forward direction (X-axis in local frame)
        world_forward = robot_indicator_mat[:, 0]  # Column 0 is the X direction

        # Apply offset to the ray start position based on the forward orientation
        forward_offset = 1e-6 * world_forward
        ray_start += forward_offset

        # Rotate the forward direction by every ray's rotation matrix in one
        # batched matmul instead of a Python loop over nrays.
        rotated_dirs = rot_mats @ world_forward[:2]  # shape (nrays, 2)
        ray_dirs[:, 0] = rotated_dirs[:, 0]
        ray_dirs[:, 1] = rotated_dirs[:, 1]
        ray_dirs[:, 2] = world_forward[2]
        ray_dirs *= ray_length

        mujoco.mj_multiRay(
            self.model,
            self.data,
            ray_start.flatten(),
            ray_dirs.flatten(),
            self._raycast_geomgroup,
            flg_static,
            bodyexclude,
            geomids,
            fractions,
            None,
            nrays,
            ray_length
        )

        return geomids, fractions  # Arrays of hit geom IDs and fractions

    def _setup_vectorized_movement(self):
        """Precompute per-robot address arrays so that every robot's movement
        can be advanced per substep with batched numpy ops (step_move_all)
        instead of a Python loop calling step_move() once per robot."""
        robot_ids = list(self.robot_mujoco_body_ids.values())
        n = len(robot_ids)

        self._mv_robot_ids = np.array(robot_ids, dtype=np.int64)
        self._mv_index = {body_id: i for i, body_id in enumerate(robot_ids)}
        self._mv_qpos_yaw_addr = np.array(
            [self.model.jnt_qposadr[self.robots_components_ids[body_id][2]] for body_id in robot_ids],
            dtype=np.int64,
        )
        self._mv_qvel_x_addr = np.array(
            [self.robots_components_ids[body_id][0] for body_id in robot_ids], dtype=np.int64
        )
        self._mv_qvel_y_addr = np.array(
            [self.robots_components_ids[body_id][1] for body_id in robot_ids], dtype=np.int64
        )

        self._mv_yaw_original = np.zeros(n, dtype=np.float64)
        self._mv_yaw_current = np.zeros(n, dtype=np.float64)
        self._mv_rotation_step_size = np.zeros(n, dtype=np.float64)
        self._mv_current_speed = np.zeros(n, dtype=np.float64)
        self._mv_remaining_steps = np.zeros(n, dtype=np.int64)
        self._mv_distance_done = np.zeros(n, dtype=np.float64)
        self._mv_rotation_done = np.zeros(n, dtype=np.float64)
        self._mv_previous_pos = np.zeros((n, 3), dtype=np.float64)

    def start_move(self, robot_mujoco_body_id, speed, rotation):
        idx = self._mv_index[robot_mujoco_body_id]

        yaw_current = float(self.data.qpos[self._mv_qpos_yaw_addr[idx]])
        yaw_target = yaw_current + rotation
        current_speed = self.agent_speed * speed
        previous_pos = self.data.xpos[robot_mujoco_body_id].copy()

        self._mv_yaw_original[idx] = yaw_current
        self._mv_yaw_current[idx] = yaw_current
        self._mv_rotation_step_size[idx] = rotation / self.sim_steps_per_decission
        self._mv_current_speed[idx] = current_speed
        self._mv_remaining_steps[idx] = self.sim_steps_per_decission
        self._mv_distance_done[idx] = 0.0
        self._mv_rotation_done[idx] = 0.0
        self._mv_previous_pos[idx] = previous_pos

        self.active_movements[robot_mujoco_body_id] = {
            "yaw_original": yaw_current,
            "yaw_current": yaw_current,
            "yaw_target": yaw_target,
            "remaining_steps": self.sim_steps_per_decission,
            "rotation_step_size": self._mv_rotation_step_size[idx],
            "current_speed": current_speed,
            "distance_done": 0,
            "rotation_done": 0,
            "previous_pos": previous_pos,
            "finished": False
        }

    def step_move_all(self):
        """Advances every robot with a pending movement by one substep.
        Vectorized equivalent of calling step_move() once per robot: the
        per-robot Python overhead collapses into a handful of batched numpy
        ops.
        """
        active = self._mv_remaining_steps > 0
        if not np.any(active):
            return

        self._mv_remaining_steps[active] -= 1
        self._mv_yaw_current[active] += self._mv_rotation_step_size[active]
        self.data.qpos[self._mv_qpos_yaw_addr[active]] = self._mv_yaw_current[active]

        speed = self._mv_current_speed[active]
        yaw = self._mv_yaw_current[active]
        self.data.qvel[self._mv_qvel_x_addr[active]] = speed * np.cos(yaw)
        self.data.qvel[self._mv_qvel_y_addr[active]] = speed * np.sin(yaw)

        current_pos = self.data.xpos[self._mv_robot_ids[active]]
        self._mv_distance_done[active] += np.linalg.norm(
            current_pos - self._mv_previous_pos[active], axis=1
        )
        self._mv_previous_pos[active] = current_pos
        self._mv_rotation_done[active] = np.abs(
            self._mv_yaw_current[active] - self._mv_yaw_original[active]
        )

    def _sync_active_movements(self):
        """Refreshes the public active_movements dict (read by subclasses for
        reward shaping) from the vectorized arrays. Done once per decision,
        after all substeps, rather than on every substep."""
        for robot_mujoco_body_id, movement in self.active_movements.items():
            idx = self._mv_index.get(robot_mujoco_body_id)
            if idx is None:
                continue
            movement["yaw_current"] = self._mv_yaw_current[idx]
            movement["remaining_steps"] = int(self._mv_remaining_steps[idx])
            movement["distance_done"] = self._mv_distance_done[idx]
            movement["rotation_done"] = self._mv_rotation_done[idx]
            movement["previous_pos"] = self._mv_previous_pos[idx].copy()
            movement["finished"] = self._mv_remaining_steps[idx] <= 0

    def step_move(self, robot_mujoco_body_id):
        """Advances a single robot's pending movement by one substep.

        Kept as a documented per-robot utility; the hot path
        (sync_wait_for_actions_completion) uses the vectorized
        step_move_all() instead.
        """
        idx = self._mv_index.get(robot_mujoco_body_id)
        if idx is None:
            self.active_movements[robot_mujoco_body_id] = {"finished": True}
            return True
        if self._mv_remaining_steps[idx] <= 0:
            self.active_movements.setdefault(robot_mujoco_body_id, {"finished": True})["finished"] = True
            return True

        self._mv_remaining_steps[idx] -= 1
        self._mv_yaw_current[idx] += self._mv_rotation_step_size[idx]
        self.data.qpos[self._mv_qpos_yaw_addr[idx]] = self._mv_yaw_current[idx]

        speed = self._mv_current_speed[idx]
        yaw = self._mv_yaw_current[idx]
        self.data.qvel[self._mv_qvel_x_addr[idx]] = speed * np.cos(yaw)
        self.data.qvel[self._mv_qvel_y_addr[idx]] = speed * np.sin(yaw)

        current_pos = self.data.xpos[robot_mujoco_body_id]
        self._mv_distance_done[idx] += np.linalg.norm(current_pos - self._mv_previous_pos[idx])
        self._mv_previous_pos[idx] = current_pos.copy()
        self._mv_rotation_done[idx] = abs(self._mv_yaw_current[idx] - self._mv_yaw_original[idx])

        finished = self._mv_remaining_steps[idx] <= 0

        movement = self.active_movements.get(robot_mujoco_body_id)
        if movement is not None:
            movement["yaw_current"] = self._mv_yaw_current[idx]
            movement["remaining_steps"] = int(self._mv_remaining_steps[idx])
            movement["distance_done"] = self._mv_distance_done[idx]
            movement["rotation_done"] = self._mv_rotation_done[idx]
            movement["previous_pos"] = self._mv_previous_pos[idx].copy()
            movement["finished"] = finished

        return finished

    def distance_xy(self, body_id_1, body_id_2):
        """
        Compute the Euclidean distance between two objects in the X-Y plane.
        
        Args:
            body_id_1: The ID of the first body.
            body_id_2: The ID of the second body.
        
        Returns:
            The Euclidean distance between the two objects in the X-Y plane.
        """

        # Get positions
        pos1 = self.data.xpos[body_id_1]
        pos2 = self.data.xpos[body_id_2]

        distance = np.linalg.norm(pos1[0:2] - pos2[0:2])
        return distance

    def relative_distance_vector(self, body_id_1, body_id_2):
        """
        Compute the distance vector from object 1 to object 2 in object 1's local frame,
        and also return the difference in yaw (orientation) between the two bodies.
        
        Args:
            body_id_1: The ID of the first body (reference).
            body_id_2: The ID of the second body.
        
        Returns:
            A tuple: 
                - A NumPy array representing the distance vector in object 1's local frame.
                - A float representing the difference in yaw (orientation) between the two bodies.
        """
        if body_id_1 == -1 or body_id_2 == -1:
            raise ValueError("Invalid body IDs. Ensure both objects exist in the model.")

        # Get positions
        pos1 = self.data.xpos[body_id_1]  # (x, y, z) position of Object 1
        pos2 = self.data.xpos[body_id_2]  # (x, y, z) position of Object 2

        # Compute global distance vector
        distance_vector = pos2 - pos1  # (dx, dy, dz)

        # Get quaternion of Object 1
        quat1 = self.data.xquat[body_id_1]
        # Compute yaw angle for body 1
        yaw1 = np.arctan2(2 * (quat1[0] * quat1[3] + quat1[1] * quat1[2]),  
                        1 - 2 * (quat1[2]**2 + quat1[3]**2))

        # Get quaternion of Object 2
        quat2 = self.data.xquat[body_id_2]
        # Compute yaw angle for body 2
        yaw2 = np.arctan2(2 * (quat2[0] * quat2[3] + quat2[1] * quat2[2]),  
                        1 - 2 * (quat2[2]**2 + quat2[3]**2))

        # Compute the rotation matrix for body 1's yaw
        rot_matrix1 = np.array([
            [np.cos(-yaw1), -np.sin(-yaw1), 0],  # Rotate in the opposite direction
            [np.sin(-yaw1),  np.cos(-yaw1), 0],
            [0,             0,            1]  # Z-axis remains unchanged
        ])

        # Transform distance vector into Object 1's local frame
        local_distance_vector = rot_matrix1 @ distance_vector

        # Compute the yaw difference between body 1 and body 2
        yaw_difference = yaw2 - yaw1
        # Normalize the yaw difference to be between -pi and pi
        yaw_difference = (yaw_difference + np.pi) % (2 * np.pi) - np.pi

        return local_distance_vector, yaw_difference

    # Generate XML for MuJoCo
    def generate_mujoco_xml(self, num_robots:int=1):

        xml = f"""<mujoco model="swarm_robots">
        <option timestep="0.01" gravity="0 0 -9.81"/>
        <visual>
            <headlight diffuse="0.8 0.8 0.8" ambient="0.8 0.8 0.8" specular="0 0 0"/>
            <rgba haze="0.15 0.25 0.35 1"/>
            <global azimuth="120" elevation="-20"/>
        </visual>
        <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
            <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.9 0.9 0.9" rgb2="0.7 0.7 0.7"
            markrgb="0.8 0.8 0.8" width="300" height="300"/>
            <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.05"/>
        </asset>
        <worldbody>
            <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" friction="0.01 0.01 0.01"/>"""

        # Generate random robots
        for i in range(num_robots):
            # In the case of joint slide, the position is relative to the parent body
            # So we need to set the position of the parent body to 0, 0, 0
            x, y = 0, 0
            r, g, b = self.np_random.random(3)  # Random color

            xml += f"""
            <body name="robot_{i}" pos="{x} {y} 0.01">
                <geom name="geom_robot_{i}" group="1" type="box" size="0.01 0.01 0.01" rgba="{r} {g} {b} 1" density="5000" friction="0.01 0.01 0.01"/>
                <joint name="robot_{i}_slide_x" type="slide" axis="1 0 0"/> <!-- Move along X -->
                <joint name="robot_{i}_slide_y" type="slide" axis="0 1 0"/> <!-- Move along Y -->
                <joint name="robot_{i}_yaw" type="hinge" axis="0 0 1"/>  <!-- Rotate around Z -->
                <body name="direction_indicator_{i}" pos="0.01 0 0">
                    <geom name="indicator_{i}" type="cylinder" size="0.003 0.00001" rgba="1 1 1 1" euler="0 90 0" density="0"/>
                </body>            
            </body>"""

        xml += f"""        
            </worldbody>
        </mujoco>"""
        
        return xml


    # Trail management functions
    def _reset_agent_trails(self) -> None:
        if not self.agent_trail_enabled:
            self.agent_trails = {}
            return

        self.agent_trails = {
            robot_mujoco_body_id: deque(maxlen=self.agent_trail_max_points)
            for robot_mujoco_body_id in self.robot_mujoco_body_ids.values()
        }

    def _record_agent_trail_positions(self) -> None:
        if not self.agent_trail_enabled or not hasattr(self, "agent_trails"):
            return

        for robot_mujoco_body_id, trail in self.agent_trails.items():
            position = np.array(self.data.xpos[robot_mujoco_body_id], dtype=np.float64)
            if trail and np.linalg.norm(position[:2] - trail[-1][:2]) < 1e-5:
                continue
            trail.append(position)

    def _agent_trail_color(self, robot_mujoco_body_id: int) -> np.ndarray:
        if self.agent_trail_color is not None:
            return self.agent_trail_color.copy()

        body_geom_start = int(self.model.body_geomadr[robot_mujoco_body_id])
        body_geom_count = int(self.model.body_geomnum[robot_mujoco_body_id])
        if body_geom_count > 0:
            color = np.array(self.model.geom_rgba[body_geom_start], dtype=np.float64)
        else:
            color = np.array([0.0, 0.8, 1.0, 1.0], dtype=np.float64)
        color[3] = 1.0
        return color

    def _ensure_marker_compatibility(self, viewer) -> None:
        if getattr(viewer, "_masb3_marker_compatible", False):
            return

        def _add_marker_to_scene_compatible(viewer_self, marker: dict):
            if viewer_self.scn.ngeom >= viewer_self.scn.maxgeom:
                return

            marker = marker.copy()
            marker.pop("_masb3_agent_trail", None)
            geom = viewer_self.scn.geoms[viewer_self.scn.ngeom]
            defaults = {
                "dataid": -1,
                "objtype": mujoco.mjtObj.mjOBJ_UNKNOWN,
                "objid": -1,
                "category": mujoco.mjtCatBit.mjCAT_DECOR,
                "texid": -1,
                "texuniform": 0,
                "texrepeat": np.array([1.0, 1.0]),
                "emission": 0,
                "specular": 0.5,
                "shininess": 0.5,
                "reflectance": 0,
                "type": mujoco.mjtGeom.mjGEOM_BOX,
                "size": np.ones(3) * 0.1,
                "mat": np.eye(3),
                "rgba": np.ones(4),
            }

            for key, value in defaults.items():
                if not hasattr(geom, key):
                    continue
                attr = getattr(geom, key)
                if isinstance(value, np.ndarray):
                    attr[:] = value.reshape(attr.shape)
                elif isinstance(value, (int, float, mujoco._enums.mjtGeom, mujoco._enums.mjtObj, mujoco._enums.mjtCatBit)):
                    setattr(geom, key, value)

            fromto = marker.pop("fromto", None)
            width = float(marker.pop("width", self.agent_trail_line_width))
            geom_type = marker.get("type", mujoco.mjtGeom.mjGEOM_LINE)
            if fromto is not None:
                fromto = np.asarray(fromto, dtype=np.float64).reshape(2, 3)
                mujoco.mjv_connector(geom, geom_type, width, fromto[0], fromto[1])

            for key, value in marker.items():
                if isinstance(value, (int, float, mujoco._enums.mjtGeom, mujoco._enums.mjtObj, mujoco._enums.mjtCatBit)):
                    setattr(geom, key, value)
                elif isinstance(value, (tuple, list, np.ndarray)):
                    attr = getattr(geom, key)
                    attr[:] = np.asarray(value).reshape(attr.shape)
                elif isinstance(value, str):
                    assert key == "label", "Only label is a string in mjtGeom."
                    geom.label = value
                elif hasattr(geom, key):
                    raise ValueError(
                        "mjtGeom has attr {} but type {} is invalid".format(
                            key, type(value)
                        )
                    )
                else:
                    raise ValueError("mjtGeom doesn't have field %s" % key)

            viewer_self.scn.ngeom += 1

        viewer._add_marker_to_scene = MethodType(_add_marker_to_scene_compatible, viewer)
        viewer._masb3_marker_compatible = True

    def _add_agent_trail_markers(self) -> None:
        renderer = getattr(self, "mujoco_renderer", None)
        if renderer is None or self.render_mode is None:
            return

        get_viewer = getattr(renderer, "_get_viewer", None)
        if get_viewer is None:
            return

        viewer = get_viewer(render_mode=self.render_mode)
        if viewer is None or not hasattr(viewer, "add_marker"):
            return
        self._ensure_marker_compatibility(viewer)
        if hasattr(viewer, "_markers"):
            viewer._markers = [
                marker
                for marker in viewer._markers
                if not marker.get("_masb3_agent_trail", False)
            ]
        if not self.agent_trail_enabled:
            return

        scene = getattr(viewer, "scn", None)
        maxgeom = getattr(scene, "maxgeom", None)
        if maxgeom is None:
            segment_budget = self.agent_trail_render_max_segments
        else:
            segment_budget = min(
                self.agent_trail_render_max_segments,
                max(0, int(maxgeom) - int(self.model.ngeom) - 25),
            )
        if segment_budget <= 0:
            return

        trails = [trail for trail in self.agent_trails.values() if len(trail) >= 2]
        if not trails:
            return

        segments_per_agent = max(1, segment_budget // len(trails))

        for robot_mujoco_body_id, trail in self.agent_trails.items():
            if len(trail) < 2:
                continue

            points = list(trail)
            if len(points) > segments_per_agent + 1:
                sample_indices = np.linspace(0, len(points) - 1, segments_per_agent + 1, dtype=int)
                points = [points[index] for index in np.unique(sample_indices)]
            
            segments = list(zip(points[:-1], points[1:]))
            
            # Obtener color y asegurar que sea una lista de floats (0.0 a 1.0)
            raw_c = self._agent_trail_color(robot_mujoco_body_id)
            base_color = [float(c) for c in raw_c]
            if max(base_color) > 1.0:
                base_color = [c / 255.0 for c in base_color]

            for segment_index, (start, end) in enumerate(segments):
                # 1. Convertimos start/end a lista plana de Python (evita líos de NumPy)
                # Elevamos un pelín (0.005) para evitar el parpadeo del suelo
                coords = [
                    float(start[0]), float(start[1]), float(start[2]) + 0.005,
                    float(end[0]), float(end[1]), float(end[2]) + 0.005
                ]

                # 2. Calculamos el alpha manualmente como lista
                rgba = list(base_color)
                if self.agent_trail_color is None:
                    # Desvanecimiento progresivo
                    alpha_factor = (0.3 + 0.7 * ((segment_index + 1) / len(segments)))
                    rgba[3] = base_color[3] * alpha_factor
                else:
                    rgba[3] = 1.0 # Opaco si hay color fijo

                # 3. Dibujamos asegurando tipos básicos
                viewer.add_marker(
                    _masb3_agent_trail=True,
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=coords,  # Pasamos la lista de 6 floats
                    width=float(self.agent_trail_line_width * 0.0005),
                    rgba=rgba,      # Pasamos la lista de 4 floats
                    emission=1.0,   # Brillo propio
                    label=""        # Etiqueta vacía para evitar basura en el buffer
                )


    # End of Trail management functions
