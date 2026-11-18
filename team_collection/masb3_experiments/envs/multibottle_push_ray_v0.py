from __future__ import annotations

from typing import Any
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

from masb3_experiments.envs.base_swarm_env import BaseSwarmEnv
from masb3_experiments.envs.robot_sensors import RobotSensors
from masb3_experiments.envs.physical_models import make_body, rotation


class MultiBottlePushRay(BaseSwarmEnv):
    def __init__(
        self,
        num_agents: int = 2,
        num_bottles: int = 1,
        agent_speed: float = 0.2,
        nrays: int = 9,
        span_angle_degrees: int = 120,
        bottle_mass: float = 0.05,
        robot_mass: float = 1.0,
        use_first_agent_camera: bool = False,
        **kwargs,
    ) -> None:
        if nrays != 9 or span_angle_degrees != 120:
            raise ValueError("Legacy sensors require nrays=9 and span_angle_degrees=120")
        if num_agents < 1 or num_bottles < 1 or bottle_mass <= 0 or robot_mass <= 0:
            raise ValueError("Counts and masses must be positive")
        self.num_bottles = num_bottles
        self.bottle_mass = bottle_mass
        self.robot_mass = robot_mass
        self.robot_speed_limit = agent_speed
        self.target_radius = 0.3
        self.target_visual_radius = 0.35
        self.spawn_radius = 3.0
        self.spawn_clearance = 0.05
        # Planar rigid bodies: DOF friction models sliding resistance on grass.
        self.bottle_slide_friction_coeff = 0.1
        self.bottle_slide_damping_per_kg = 0.4
        self.bottle_yaw_damping_per_inertia = 0.5
        self.bottle_yaw_friction_coeff = 0.05
        kwargs.setdefault("camera_config", {
            "distance": 12.0, "elevation": -35.0, "azimuth": 135.0,
            "lookat": [0.0, 0.0, 1.0],
        })
        super().__init__(
            num_robots=num_agents,
            agent_speed=agent_speed,
            nrays=nrays,
            span_angle_degrees=span_angle_degrees,
            forward_only=False,
            obs_body_prefixes=["bottle", "robot"],
            use_first_agent_camera=use_first_agent_camera,
            **kwargs,
        )

        self.velocity_actuators = np.array([
            [self.model.actuator(f"robot_{i}_velocity_{axis}").id for axis in ('x', 'y', 'yaw')]
            for i in range(num_agents)
        ])
        self.mujoco_bottle_ids = [self.model.body(f"bottle_{i}").id for i in range(num_bottles)]
        owners = self.model.body_rootid[self.model.geom_bodyid]
        self.robot_geom_ids = {name: np.flatnonzero(owners == body)
                               for name, body in self.robot_mujoco_body_ids.items()}
        self.bottle_geom_ids = {body: np.flatnonzero(owners == body) for body in self.mujoco_bottle_ids}
        self.bottle_qpos_addrs = {
            bottle_id: self.model.jnt_qposadr[self.model.body_jntadr[bottle_id]]
            for bottle_id in self.mujoco_bottle_ids
        }
        self.bottle_qvel_addrs = {
            bottle_id: self.model.jnt_dofadr[self.model.body_jntadr[bottle_id]]
            for bottle_id in self.mujoco_bottle_ids
        }
        self.bottle_radii = {body: self.bottle_radii_by_name[self.model.body(body).name]
                             for body in self.mujoco_bottle_ids}
        self.target_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.pending_bottle_ids = self.mujoco_bottle_ids.copy()
        self.bottle_previous_distances: dict[int, float] = {}
        self.robot_sensors = {
            name: RobotSensors(self, index) for index, name in enumerate(self.agents)
        }
        self.sensors_by_body = {sensor.body_id: sensor for sensor in self.robot_sensors.values()}
        self.ray_geom_types = np.full(self.model.ngeom, 3, dtype=np.int32)
        for sensor in self.robot_sensors.values():
            self.ray_geom_types[sensor.geom_ids] = 4
        for i in range(self.num_bottles):
            self.ray_geom_types[self.bottle_geom_ids[self.mujoco_bottle_ids[i]]] = 0
        for agent in self.agents.values():
            agent.observation_space = gym.spaces.Box(
                -np.inf, np.inf, shape=(RobotSensors.observation_size,), dtype=np.float32)

    def render(self):
        viewer = self.mujoco_renderer._get_viewer(self.render_mode)
        for sensor in self.robot_sensors.values():
            sensor.update(remember=False)
            sensor.render_rays(viewer)
        return super().render()

    def perform_raycast(self, robot_mujoco_body_id, ray_length=2.0):
        """Expose the same metric head rays used by the policy observations."""
        sensor = self.sensors_by_body[robot_mujoco_body_id]
        return sensor.raycaster.perform_raycast(robot_mujoco_body_id, ray_length)

    def get_observation(self, agent_id: str) -> np.ndarray:
        sensor = self.robot_sensors[agent_id]
        sensor.update()
        return sensor.get_observation()

    def reset_model(self) -> None:
        self._reset_agent_trails()
        self.pending_bottle_ids = self.mujoco_bottle_ids.copy()
        self.active_movements = {}
        self._mv_remaining_steps.fill(0)
        self.bottle_previous_distances = {}
        self.bottle_weights = {}
        for sensor in self.robot_sensors.values():
            sensor.detected_type = -1
        for _ in range(20):
            qpos = self.init_qpos.copy()
            placed = []
            try:
                for name, body in self.robot_mujoco_body_ids.items():
                    radius = self.robot_radii[name]
                    xy = self._sample_spawn_xy(placed, radius, 0, self.spawn_radius - radius)
                    placed.append((np.array(xy), radius))
                    addr = self.model.jnt_qposadr[self.model.body_jntadr[body]]
                    qpos[addr:addr + 3] = [*xy, self.np_random.uniform(-np.pi, np.pi)]
                for body in self.mujoco_bottle_ids:
                    radius = self.bottle_radii[body]
                    xy = self._sample_spawn_xy(placed, radius, self.target_radius + radius + self.spawn_clearance,
                                               self.spawn_radius - radius)
                    placed.append((np.array(xy), radius))
                    addr = self.bottle_qpos_addrs[body]
                    qpos[addr:addr + 3] = [*xy, self.np_random.uniform(-np.pi, np.pi)]
            except RuntimeError:
                continue
            break
        else:
            raise ValueError("Cannot place full-size robots and bottles without overlap; reduce counts")
        self.data.ctrl[:] = 0
        self.set_state(qpos, np.zeros(self.model.nv))
        for body in self.mujoco_bottle_ids:
            self.bottle_previous_distances[body] = self.distance_xy(body, self.target_id)
            self.bottle_weights[body] = float(self.model.body_mass[body])
        self._configure_bottle_dynamics()

    def _sample_spawn_xy(self, placed, radius, min_radius, max_radius):
        for _ in range(2000):
            distance = np.sqrt(self.np_random.uniform(min_radius**2, max_radius**2))
            angle = self.np_random.uniform(-np.pi, np.pi)
            point = distance * np.array([np.cos(angle), np.sin(angle)])
            if all(np.linalg.norm(point - xy) >= radius + other_radius + self.spawn_clearance
                   for xy, other_radius in placed):
                return point
        raise RuntimeError("No room for a collision-free spawn")

    def step_move_all(self):
        """Drive physical bodies with velocity servos, rather than teleport yaw.

        Policy actions remain forward speed and rotation. Contact forces can
        slow or block the robot without being overwritten at every substep.
        """
        active = self._mv_remaining_steps > 0
        yaw = self.data.qpos[self._mv_qpos_yaw_addr]
        positions = self.data.xpos[self._mv_robot_ids]
        self._mv_distance_done += np.linalg.norm(positions - self._mv_previous_pos, axis=1)
        self._mv_previous_pos[:] = positions
        desired = np.zeros((len(self._mv_robot_ids), 3))
        desired[active, 0] = self._mv_current_speed[active] * np.cos(yaw[active])
        desired[active, 1] = self._mv_current_speed[active] * np.sin(yaw[active])
        desired[active, 2] = self._mv_rotation_step_size[active] / self.dt
        self.data.ctrl[self.velocity_actuators] = desired
        self._mv_remaining_steps[active] -= 1

    def _sync_active_movements(self):
        self._mv_yaw_current[:] = self.data.qpos[self._mv_qpos_yaw_addr]
        positions = self.data.xpos[self._mv_robot_ids]
        self._mv_distance_done += np.linalg.norm(positions - self._mv_previous_pos, axis=1)
        self._mv_previous_pos[:] = positions
        self._mv_rotation_done[:] = np.abs(self._mv_yaw_current - self._mv_yaw_original)
        super()._sync_active_movements()

    def _contact_pairs(self):
        owners = self.model.body_rootid[self.model.geom_bodyid]
        return {tuple(sorted((int(owners[c.geom1]), int(owners[c.geom2]))))
                for c in self.data.contact if c.efc_address >= 0}

    def _configure_bottle_dynamics(self) -> None:
        for bottle_id in self.mujoco_bottle_ids:
            bottle_qvel_addr = self.bottle_qvel_addrs[bottle_id]
            mass = float(self.model.body_mass[bottle_id])
            frame = rotation(self.model.body_iquat[bottle_id])
            yaw_inertia = float(np.sum(frame[2]**2 * self.model.body_inertia[bottle_id]))
            self.model.dof_damping[bottle_qvel_addr:bottle_qvel_addr + 2] = (
                mass * self.bottle_slide_damping_per_kg
            )
            self.model.dof_damping[bottle_qvel_addr + 2] = (
                yaw_inertia * self.bottle_yaw_damping_per_inertia
            )
            self.model.dof_frictionloss[bottle_qvel_addr:bottle_qvel_addr + 2] = (
                self.bottle_slide_friction_coeff * mass * 9.81
            )
            self.model.dof_frictionloss[bottle_qvel_addr + 2] = (
                self.bottle_yaw_friction_coeff * yaw_inertia
            )

    def evaluate_env_state(self) -> tuple[dict[str, float], bool, bool, dict[str, Any]]:
        rewards: dict[str, float] = {agent_id: 0.0 for agent_id in self.agents}
        terminated = False
        truncated = False
        infos: dict[str, Any] = {}

        contacts = self._contact_pairs()
        progress_rewards: dict[int, float] = {}
        #per_bottle_reward = 1000.0 / max(1, self.num_bottles)
        per_bottle_reward = 100

        # Optimal pusher count is scaled with the actual compound-body mass
        # and clamped to at least 1 so a single agent on a very light
        # bottle is never penalized. Computed once here and reused below by the delivering
        # reward, approaching reward and overcrowding penalty, instead of recomputing per section.
        max_pushers_per_bottle = {
            bottle_id: max(1, int(self.bottle_weights[bottle_id] * 8))
            for bottle_id in self.pending_bottle_ids
        }

        # REWARD FOR DELIVERING BOTTLES
        for bottle_id in list(self.pending_bottle_ids): # Copy to allow removal during iteration
            distance_bottle_target = self.distance_xy(bottle_id, self.target_id)
            previous_distance = self.bottle_previous_distances.get(bottle_id, distance_bottle_target)
            incremental_progress = previous_distance - distance_bottle_target
            self.bottle_previous_distances[bottle_id] = distance_bottle_target
            progress_rewards[bottle_id] = incremental_progress

            if distance_bottle_target < self.target_radius:
                contributing_agents = []
                for agent_id in self.agents:
                    robot_body_id = self.robot_mujoco_body_ids[agent_id]
                    if tuple(sorted((robot_body_id, bottle_id))) in contacts and self.is_pushing_toward_target(agent_id, bottle_id, max_angle_deg=45): # Only if it is contributing
                        contributing_agents.append(agent_id)
                # Discount only applies when over-assigned (more contributors than optimal): the
                # min(..., 1.0) caps the factor at exactly 1.0 at/below the optimal, so per-agent
                # magnitude is unchanged there. Mirrors protection_optimal_factor in swarm_encirclement_env.py.
                optimal_factor = min(max_pushers_per_bottle[bottle_id] / max(len(contributing_agents), 1), 1.0)
                for agent_id in contributing_agents:
                    rewards[agent_id] += per_bottle_reward * optimal_factor
                print(f"Bottle {bottle_id} delivered to target!")
                self.dissapear_body(bottle_id)
                self.pending_bottle_ids.remove(bottle_id)

        # TIME PENALTY, scaled by ratio of bottles still pending so serial completion accumulates
        # more cost over the episode than resolving several bottles in parallel
        for agent_id in self.agents:
            rewards[agent_id] -= 0.1 * len(self.pending_bottle_ids)/self.num_bottles
        
        # REWARD FOR APPROACHING BOTTLES
        # Active contact + alignment is computed once here and reused by the overcrowding penalty below,
        # instead of each bottle re-deriving physical contact and is_pushing_toward_target again.
        pushers_by_bottle: dict[int, list[tuple[str, bool]]] = {bottle_id: [] for bottle_id in self.pending_bottle_ids}
        for agent_id in self.agents:
            robot_body_id = self.robot_mujoco_body_ids[agent_id]
            closest_bottle_distance = None
            touching_bottle = False
            for bottle_id in self.pending_bottle_ids:
                distance_robot_bottle = self.distance_xy(robot_body_id, bottle_id)
                if closest_bottle_distance is None or distance_robot_bottle < closest_bottle_distance:
                    closest_bottle_distance = distance_robot_bottle
                # An actual active contact identifies a contributor at full-size geometry.
                if tuple(sorted((robot_body_id, bottle_id))) in contacts:
                    touching_bottle = True
                    is_aligned = self.is_pushing_toward_target(agent_id, bottle_id, max_angle_deg=45)
                    pushers_by_bottle[bottle_id].append((agent_id, is_aligned))
                    if not is_aligned:
                        # Always discourage pushing from the wrong side, even when the group's
                        # net progress is still positive thanks to other well-aligned agents
                        #rewards[agent_id] -= 0.1
                        rewards[agent_id] -= 0.01
                    else:
                        # Guaranteed floor for being correctly positioned and in contact, so that
                        # touching is never worse than hovering just outside the contact radius
                        # (instantaneous progress is noisy against friction/inertia and can be
                        # ~0 even when pushing correctly)
                        rewards[agent_id] += 0.1

            # Only reward based on the closest bottle to this agent (skip if none pending)
            if closest_bottle_distance is not None and not touching_bottle:
                rewards[agent_id] += geometric_distance_reward(closest_bottle_distance, 1.0, 10.0) * 0.1

        # Paid after pushers_by_bottle is fully built (not inline above) so the scaling below sees
        # the bottle's actual total contributor count. Same optimal_factor discount logic as the
        # delivering reward above: 1.0 at/below the optimal, scaled down only when over-assigned.
        for bottle_id in self.pending_bottle_ids:
            if progress_rewards[bottle_id] > 0:
                optimal_factor = min(max_pushers_per_bottle[bottle_id] / max(len(pushers_by_bottle[bottle_id]), 1), 1.0)
                for agent_id, is_aligned in pushers_by_bottle[bottle_id]:
                    if is_aligned:
                        # Progresses are in the range of 0.00x
                        rewards[agent_id] += progress_rewards[bottle_id] * 200.0 * optimal_factor

        # PENALTY FOR OVERCROWDING A SINGLE BOTTLE
        for bottle_id in self.pending_bottle_ids:
            pushing_agents = pushers_by_bottle[bottle_id]
            pushers_ratio = len(pushing_agents) / max_pushers_per_bottle[bottle_id]
            if pushers_ratio > 1:
                # 1/pushers_ratio is the same over-assignment factor used above for the reward
                # discounts (1.0 at the optimal, decaying as pushers_ratio grows); penalty is its
                # complement, a 0..1 magnitude subtracted below instead of the previous
                # tanh-based geometric_distance_reward curve.
                penalty = 1.0 - (1.0 / pushers_ratio)
                for agent_id, is_aligned in pushing_agents:
                    #if not is_aligned:
                    rewards[agent_id] -= penalty * 0.1
                    
                    
        # REWARD FOR COMPLETING THE TASK
        # QUITARLA PARA ESTABILIZAR LA SEÑAL?
        if not self.pending_bottle_ids:
            terminated = True
            print("All bottles delivered to target!")
            for agent_id in self.agents: 
                pass
                #rewards[agent_id] += per_bottle_reward * self.num_bottles / 2 # Extra bonus for all bottles delivered

        return rewards, terminated, truncated, infos

    def is_pushing_toward_target(self, agent_id: str, bottle_id: int, max_angle_deg: float) -> bool:
        """
        Check if the agent is positioned to push the bottle toward the target, within an
        angular margin. Compares the push direction (agent->bottle) against the desired
        direction (bottle->target), independent of how close the agent/bottle/target are.

        Args:
            agent_id: Registered agent identifier.
            bottle_id: MuJoCo body id of the bottle to test.
            max_angle_deg: Maximum allowed angle, in degrees, between the push direction
                and the desired direction for the agent to be considered well oriented.

        Returns:
            True if the angle between agent->bottle and bottle->target is within
            max_angle_deg, False otherwise.
        """
        robot_body_id = self.robot_mujoco_body_ids[agent_id]

        agent_xy = self.data.xpos[robot_body_id, :2]
        bottle_xy = self.data.xpos[bottle_id, :2]
        target_xy = self.data.xpos[self.target_id, :2]

        push_dir = bottle_xy - agent_xy
        push_norm = np.linalg.norm(push_dir)
        desired_dir = target_xy - bottle_xy
        desired_norm = np.linalg.norm(desired_dir)
        if push_norm < 1e-8 or desired_norm < 1e-8:
            return False

        cos_angle = np.dot(push_dir, desired_dir) / (push_norm * desired_norm)
        return cos_angle >= np.cos(np.radians(max_angle_deg))

    def dissapear_body(self, body_id: int) -> None:
        bottle_qpos_addr = self.bottle_qpos_addrs.get(body_id)
        bottle_qvel_addr = self.bottle_qvel_addrs.get(body_id)
        if bottle_qpos_addr is None or bottle_qvel_addr is None:
            super().dissapear_body(body_id)
            return

        self.data.qpos[bottle_qpos_addr:bottle_qpos_addr + 3] = [0.0, -1000.0, 0.0]
        self.data.qvel[bottle_qvel_addr:bottle_qvel_addr + 3] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def generate_mujoco_xml(self, num_robots: int = 1) -> str:
        xml = f"""<mujoco model="swarm_bottles">
        <option timestep="0.01" gravity="0 0 -9.81"/>
        <visual>
            <headlight diffuse="0.8 0.8 0.8" ambient="0.8 0.8 0.8" specular="0 0 0"/>
            <global azimuth="120" elevation="-20"/>
        </visual>
        <asset>
            <texture name="sky" type="skybox" builtin="flat" rgb1="0.45 0.72 0.95" rgb2="0.45 0.72 0.95" width="512" height="3072"/>
            <texture name="grass_texture" type="2d" builtin="flat" rgb1="0.20 0.40 0.10" mark="random" markrgb="0.36 0.53 0.16" random="0.35" width="512" height="512"/>
            <material name="grass" texture="grass_texture" texrepeat="8 8" texuniform="true" rgba="1 1 1 1" emission="0.15" specular="0" shininess="0" reflectance="0"/>
        </asset>
        <worldbody>
            <light pos="0 0 5" dir="0 0 -1" directional="true"/>
            <geom name="floor" size="4 4 0.1" type="plane" material="grass" contype="2" conaffinity="2" friction="0.3 0.005 0.0001"/>"""

        self.robot_radii = {}
        self.robot_heights = {}
        self.bottle_radii_by_name = {}
        for i in range(num_robots):
            body, radius, height = make_body('robot', i, self.robot_mass)
            self.robot_radii[f'agrobot_{i}'] = radius
            self.robot_heights[f'agrobot_{i}'] = height
            xml += ET.tostring(body, encoding='unicode')
        for i in range(self.num_bottles):
            body, radius, _ = make_body('bottle', i, self.bottle_mass)
            self.bottle_radii_by_name[f'bottle_{i}'] = radius
            xml += ET.tostring(body, encoding='unicode')

        xml += f"""
            <body name="target" pos="0 0 0.00005">
                <geom name="geom_target" type="cylinder" size="{self.target_visual_radius} 0.0001" rgba="0.0 0.8 0.0 0.4" density="0" contype="0" conaffinity="0" />
            </body>
        """
        xml += "</worldbody><actuator>"
        for i in range(num_robots):
            for axis in ('x', 'y', 'yaw'):
                limit = 0.8 if axis == 'yaw' else self.robot_speed_limit
                gain = (10 if axis == 'yaw' else 100) * self.robot_mass
                force = (5 if axis == 'yaw' else 20) * self.robot_mass
                joint = f'robot_{i}_yaw' if axis == 'yaw' else f'robot_{i}_slide_{axis}'
                actuator = ET.Element('velocity', {
                    'name': f'robot_{i}_velocity_{axis}', 'joint': joint, 'kv': str(gain),
                    'ctrllimited': 'true', 'ctrlrange': f'{-limit} {limit}',
                    'forcelimited': 'true', 'forcerange': f'{-force} {force}',
                })
                xml += ET.tostring(actuator, encoding='unicode')
        xml += "</actuator></mujoco>"

        return xml


def geometric_distance_reward(value: float, threshold_sign: float, threshold_max: float) -> float:
    """Returns a geometric reward which is positive from 0 to +1 in the range [0, threshold_sign] and negative for values larger than
    threshold_sign, approaching -1 in threshold_max  

    Args:
        value (type): distance value between 0 and infinity.A value of 0 is a reward of +1
        threshold_sign (type): threshold that divides positive and negative rewards
        threshold_max (type): maximum value of distance to generate a -1 reward

    Returns:
        float: a normalized reward between -1 and +1
    """
    value = max (value, 1e-10) # To avoid division by zero
    factor1 = (value - threshold_sign) / value
    factor2 = max(threshold_max - value, 1e-10)  # To avoid division by zero
    return -np.tanh(factor1/factor2)
