from __future__ import annotations

from typing import Any
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

from masb3_experiments.envs.base_swarm_env import BaseSwarmEnv
from masb3_experiments.envs.robot_sensors import RobotSensors
from masb3_experiments.envs.robot_gait import RobotGait
from masb3_experiments.envs.physical_models import (
    BOTTLE_CONTYPE, BOTTLE_CONAFFINITY, make_body,
)


class MultiBottleCollection(BaseSwarmEnv):
    """Raycast-based search, automatic capacity-one pickup, and station delivery.

    The policy controls search; loaded robots steer toward the station and drive forward.
    """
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
        max_agents: int = 16,
        max_bottles: int = 16,
        auto_orient_target: bool = False,
        arena_size: float = 10.0,
        robot_types: list[int] | None = None,
        waste_types: list[int] | None = None,
        allow_visible_waste_at_spawn: bool = False,
        **kwargs,
    ) -> None:
        if nrays != 9 or span_angle_degrees != 120:
            raise ValueError("Legacy sensors require nrays=9 and span_angle_degrees=120")
        if num_agents < 1 or num_bottles < 1 or bottle_mass <= 0 or robot_mass <= 0:
            raise ValueError("Counts and masses must be positive")
        if num_agents > max_agents or num_bottles > max_bottles:
            raise ValueError("Counts exceed the observation slots; increase max_agents or max_bottles")
        if not np.isfinite(arena_size) or arena_size < 8.0:
            raise ValueError("arena_size must be finite and at least 8 meters")
        # Material IDs match the ray categories: plastic, cardboard, residual.
        self.robot_types = np.asarray([0] * num_agents if robot_types is None else robot_types)
        self.waste_types = np.asarray([0] * num_bottles if waste_types is None else waste_types)
        for name, types, count in [('robot_types', self.robot_types, num_agents),
                                   ('waste_types', self.waste_types, num_bottles)]:
            if types.shape != (count,) or not np.isin(types, [0, 1, 2]).all():
                raise ValueError(f"{name} must contain {count} material IDs (0, 1 or 2)")
        self.collectible_waste = np.isin(self.waste_types, self.robot_types)
        if not self.collectible_waste.any():
            raise ValueError("At least one waste item must match a robot's material")
        self.arena_size = float(arena_size)
        self.arena_half_size = self.arena_size / 2
        self.robot_position_limit = self.arena_half_size - 0.5
        self.max_agents = max_agents
        if auto_orient_target:
            raise ValueError("Automatic target steering is incompatible with raycast-based search")
        self.max_bottles = max_bottles
        self.num_bottles = num_bottles
        self.bottle_mass = bottle_mass
        self.robot_mass = robot_mass
        self.robot_speed_limit = agent_speed
        self.target_radius = 0.6
        self.target_visual_radius = self.target_radius + 0.05
        self.spawn_radius = self.arena_size * 3.0 / 8
        self.bottle_spawn_min_radius = self.spawn_radius
        self.bottle_spawn_radius = self.arena_size * 3.5 / 8
        self.allow_visible_waste_at_spawn = allow_visible_waste_at_spawn
        self.pickup_distance = 0.08  # Distance between surfaces, not body centers.
        self.spawn_clearance = self.pickup_distance + 0.05
        self.waste_spawn_clearance = 1.0  # Minimum gap between waste bounding circles, in meters.
        self.carry_height = 0.51
        self.pickup_reward = 10.0
        self.delivery_reward = 10.0
        self.team_delivery_reward = 3.0
        self.robot_contact_penalty = 0.05
        self.approach_reward_scale = 1.0  # Reward per meter of progress.
        self.time_penalty = 0.01  # Penalità massima per passo, prima delle consegne.
        kwargs.setdefault("camera_config", {
            "distance": self.arena_size * 1.5, "elevation": -35.0, "azimuth": 135.0,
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
        self.robot_name_by_body = {body: name for name, body in self.robot_mujoco_body_ids.items()}
        self.bottle_geom_ids = {body: np.flatnonzero(owners == body) for body in self.mujoco_bottle_ids}
        self.bottle_mocap_ids = np.array([self.model.body_mocapid[body] for body in self.mujoco_bottle_ids])
        self.bottle_radii = np.array([self.bottle_radii_by_name[f'bottle_{i}'] for i in range(num_bottles)])
        self.bottle_heights = self.model.body_pos[self.mujoco_bottle_ids, 2].copy()
        self.target_id = self.model.body('target').id
        self.robot_names = list(self.agents)
        self.previous_robot_positions = self.data.xpos[self._mv_robot_ids, :2].copy()
        self.loads = np.full(num_agents, -1, dtype=int)
        self.carriers = np.full(num_bottles, -1, dtype=int)
        self.delivered = np.zeros(num_bottles, dtype=bool)
        self.known_bottles = np.zeros(num_bottles, dtype=bool)
        self.robot_sensors = {
            name: RobotSensors(self, index) for index, name in enumerate(self.agents)
        }
        self.sensors_by_body = {sensor.body_id: sensor for sensor in self.robot_sensors.values()}
        self.robot_gait = RobotGait(self)
        self.ray_geom_types = np.full(self.model.ngeom, 3, dtype=np.int32)
        for sensor in self.robot_sensors.values():
            self.ray_geom_types[sensor.geom_ids] = 4
        for i in range(self.num_bottles):
            self.ray_geom_types[self.bottle_geom_ids[self.mujoco_bottle_ids[i]]] = self.waste_types[i]
        for agent in self.agents.values():
            agent.observation_space = gym.spaces.Box(
                low=np.array([-np.inf, -np.inf, 0.0, 0.0] + [0.0] * 66, dtype=np.float32),
                high=np.array([np.inf, np.inf, self.max_bottles, 1.0] + [1.0] * 66, dtype=np.float32),
                dtype=np.float32,
            )

    def render(self):
        if self.render_mode is None:
            return super().render()
        self._update_carried_bottles()
        viewer = self.mujoco_renderer._get_viewer(self.render_mode)
        viewer.vopt.geomgroup[3] = 1  # Cargo stays visible, but outside the raycast groups.
        self._ensure_marker_compatibility(viewer)
        for sensor in self.robot_sensors.values():
            sensor.update()
            sensor.render_rays(viewer)
        with self.robot_gait.pose():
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
        self.active_movements = {}
        self._mv_remaining_steps.fill(0)
        self.loads.fill(-1)
        self.carriers.fill(-1)
        self.delivered.fill(False)
        self.known_bottles.fill(False)
        for bottle, body in enumerate(self.mujoco_bottle_ids):
            ids = self.bottle_geom_ids[body]
            # Black bags are passable; reset must preserve this after delivery.
            passable = self.waste_types[bottle] == 2
            self.model.geom_contype[ids] = 0 if passable else BOTTLE_CONTYPE
            self.model.geom_conaffinity[ids] = 0 if passable else BOTTLE_CONAFFINITY
            self.model.geom_group[ids] = 2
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
                for i, radius in enumerate(self.bottle_radii):
                    xy = self._sample_spawn_xy(
                        placed, radius, self.bottle_spawn_min_radius,
                        self.bottle_spawn_radius - radius,
                        hide_from_robots=not self.allow_visible_waste_at_spawn,
                    )
                    placed.append((np.array(xy), radius))
                    self.data.mocap_pos[self.bottle_mocap_ids[i]] = [*xy, self.bottle_heights[i]]
                    yaw = self.np_random.uniform(-np.pi, np.pi) / 2
                    self.data.mocap_quat[self.bottle_mocap_ids[i]] = [np.cos(yaw), 0, 0, np.sin(yaw)]
            except RuntimeError:
                continue
            break
        else:
            constraint = "" if self.allow_visible_waste_at_spawn else " outside robot sensing range"
            raise ValueError(f"Cannot place separated waste{constraint}; reduce counts or increase arena_size")
        self.data.ctrl[:] = 0
        self.set_state(qpos, np.zeros(self.model.nv))
        self.previous_robot_positions[:] = self.data.xpos[self._mv_robot_ids, :2]
        self.robot_gait.reset()

    def _sample_spawn_xy(self, placed, radius, min_radius, max_radius, hide_from_robots=False):
        robot_count = len(self.robot_names)
        robots, waste = placed[:robot_count], placed[robot_count:]
        for _ in range(2000):
            distance = np.sqrt(self.np_random.uniform(min_radius**2, max_radius**2))
            angle = self.np_random.uniform(-np.pi, np.pi)
            point = distance * np.array([np.cos(angle), np.sin(angle)])
            if hide_from_robots and any(
                np.linalg.norm(point - xy) <= RobotSensors.ray_length + 0.35 + radius
                for xy, _ in robots
            ):
                continue
            if any(
                np.linalg.norm(point - xy) < radius + other_radius + self.waste_spawn_clearance
                for xy, other_radius in waste
            ):
                continue
            if all(np.linalg.norm(point - xy) >= radius + other_radius + self.spawn_clearance
                   for xy, other_radius in placed):
                return point
        raise RuntimeError("No room for a collision-free spawn")

    def step_move_all(self):
        """Drive physical bodies with velocity servos, rather than teleport yaw.

        Contact forces can slow or block the robot without being overwritten
        at every substep.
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
        for robot in np.flatnonzero(active & (self.loads >= 0)):
            delta = self.data.xpos[self.target_id, :2] - positions[robot, :2]
            angle = np.arctan2(delta[1], delta[0]) - yaw[robot]
            angle = np.arctan2(np.sin(angle), np.cos(angle))
            # Turn in place until facing the station; reverse actions become forward speed.
            speed = abs(self._mv_current_speed[robot]) if abs(angle) < np.deg2rad(15) else 0.0
            desired[robot, :2] = speed * np.array([np.cos(yaw[robot]), np.sin(yaw[robot])])
            desired[robot, 2] = np.clip(2 * angle, -0.8, 0.8)
        self.data.ctrl[self.velocity_actuators] = desired
        self._mv_remaining_steps[active] -= 1

    def _sync_active_movements(self):
        self._mv_yaw_current[:] = self.data.qpos[self._mv_qpos_yaw_addr]
        positions = self.data.xpos[self._mv_robot_ids]
        self._mv_distance_done += np.linalg.norm(positions - self._mv_previous_pos, axis=1)
        self._mv_previous_pos[:] = positions
        self._mv_rotation_done[:] = np.abs(self._mv_yaw_current - self._mv_yaw_original)
        super()._sync_active_movements()

    def do_simulation(self, ctrl, n_frames):
        super().do_simulation(ctrl, n_frames)
        self._update_carried_bottles()
        self.robot_gait.update(n_frames * self.model.opt.timestep)

    def _update_carried_bottles(self):
        for robot, bottle in enumerate(self.loads):
            if bottle >= 0:
                body = self.robot_mujoco_body_ids[self.robot_names[robot]]
                mocap = self.bottle_mocap_ids[bottle]
                self.data.mocap_pos[mocap] = [*self.data.xpos[body, :2], self.carry_height]
                self.data.mocap_quat[mocap] = self.data.xquat[body]
        if np.any(self.loads >= 0):
            mujoco.mj_forward(self.model, self.data)

    def _pickup_gap(self, robot, bottle):
        """Only nearby geometry pairs need an exact surface-distance query."""
        name = self.robot_names[robot]
        body = self.robot_mujoco_body_ids[name]
        target = self.mujoco_bottle_ids[bottle]
        distance = self.distance_xy(body, target)
        if distance > self.robot_radii[name] + self.bottle_radii[bottle] + self.pickup_distance:
            return np.inf
        gap = self.pickup_distance + 1
        for robot_geom in self.robot_geom_ids[name]:
            for bottle_geom in self.bottle_geom_ids[target]:
                gap = min(gap, mujoco.mj_geomDistance(self.model, self.data, int(robot_geom),
                                                     int(bottle_geom), self.pickup_distance + 1, None))
        return gap

    def _approach_rewards(self) -> dict[str, float]:
        """Reward individuale: progresso in metri verso un obiettivo disponibile."""
        positions = self.data.xpos[self._mv_robot_ids, :2]
        station = self.data.xpos[[self.target_id], :2]
        rewards = dict.fromkeys(self.robot_names, 0.0)
        for robot, name in enumerate(self.robot_names):
            sensor = self.robot_sensors[name]
            sensor.update()
            visible_geoms = sensor.ray_geomids[sensor.ray_geomids >= 0]
            visible = np.array([
                np.any(np.isin(visible_geoms, self.bottle_geom_ids[body]))
                for body in self.mujoco_bottle_ids
            ])
            self.known_bottles |= visible
            available = (visible & (self.carriers < 0) & ~self.delivered
                         & (self.waste_types == self.robot_types[robot]))
            # Robot carico: rientro alla stazione, sempre nota.
            # Robot vuoto: solo bottiglie libere attualmente visibili nei raggi.
            # Senza obiettivi visibili non viene assegnato un bonus di ricerca.
            targets = (station if self.loads[robot] >= 0 else
                       self.data.mocap_pos[self.bottle_mocap_ids[available], :2])
            if len(targets):
                # Confronta le due posizioni con lo stesso insieme di obiettivi:
                # positivo avvicinandosi, negativo allontanandosi, zero da fermi.
                # Cambi di visibilità o raccolte altrui non producono da soli bonus.
                before = np.linalg.norm(targets - self.previous_robot_positions[robot], axis=1).min()
                after = np.linalg.norm(targets - positions[robot], axis=1).min()
                rewards[name] = float(self.approach_reward_scale * (before - after))
        self.previous_robot_positions[:] = positions
        return rewards

    def _robot_contact_penalties(self) -> dict[str, float]:
        """Penalizza solo contatti fisici tra robot diversi, una volta per robot."""
        touching = set()
        for contact in self.data.contact:
            # MuJoCo può includere coppie vicine ma ancora separate.
            if contact.dist > 0:
                continue
            roots = self.model.body_rootid[self.model.geom_bodyid[[contact.geom1, contact.geom2]]]
            first = self.robot_name_by_body.get(int(roots[0]))
            second = self.robot_name_by_body.get(int(roots[1]))
            if first is not None and second is not None and first != second:
                touching.update((first, second))
        # Non contare più volte zampe/torso o il contatto con più robot.
        # Pavimento, bottiglie e autocontatti non contribuiscono alla penalità.
        return {name: self.robot_contact_penalty if name in touching else 0.0
                for name in self.robot_names}

    def evaluate_env_state(self) -> tuple[dict[str, float], bool, bool, dict[str, Any]]:
        # Calcola il progresso prima di pickup/scarico: il tragitto appena compiuto
        # viene valutato in base al carico con cui il robot ha iniziato il passo.
        approach_rewards = self._approach_rewards()
        pickups, deliveries = {}, {}
        # A full robot can only unload; other bottles never replace its cargo.
        loaded_at_start = self.loads >= 0
        station = self.data.xpos[self.target_id, :2]
        for robot in np.flatnonzero(loaded_at_start):
            name = self.robot_names[robot]
            body = self.robot_mujoco_body_ids[name]
            if np.linalg.norm(self.data.xpos[body, :2] - station) <= self.target_radius:
                bottle = int(self.loads[robot])
                self.delivered[bottle] = True
                self.carriers[bottle] = -1
                self.loads[robot] = -1
                self.data.mocap_pos[self.bottle_mocap_ids[bottle]] = [0, -1000, self.bottle_heights[bottle]]
                deliveries[name] = bottle

        # This only resolves simultaneous pickup events within reach. It does
        # not assign targets or choose a route for any policy.
        candidates = []
        for robot in np.flatnonzero(~loaded_at_start):
            for bottle in np.flatnonzero((self.carriers < 0) & ~self.delivered):
                if self.waste_types[bottle] != self.robot_types[robot]:
                    continue
                gap = self._pickup_gap(robot, bottle)
                if gap <= self.pickup_distance:
                    candidates.append((gap, int(robot), int(bottle)))
        for _, robot, bottle in sorted(candidates):
            if self.loads[robot] < 0 and self.carriers[bottle] < 0:
                self.loads[robot] = bottle
                self.carriers[bottle] = robot
                ids = self.bottle_geom_ids[self.mujoco_bottle_ids[bottle]]
                # Carried/delivered items are not ground obstacles or ray targets.
                self.model.geom_contype[ids] = 0
                self.model.geom_conaffinity[ids] = 0
                self.model.geom_group[ids] = 3
                pickups[self.robot_names[robot]] = bottle
        self._update_carried_bottles()
        mujoco.mj_forward(self.model, self.data)
        collectible_delivered = self.delivered[self.collectible_waste]
        success = bool(collectible_delivered.all())

        # Penalità temporale uguale per tutti, come in multiblock_push_ray.
        # Conta solo gli oggetti raccoglibili non consegnati, inclusi i carichi.
        # I materiali senza un team sono distrattori e non prolungano il compito.
        pending_count = int(np.count_nonzero(~collectible_delivered))
        step_penalty = self.time_penalty * pending_count / len(collectible_delivered)


        # Ogni consegna paga +3 solo ai robot specializzati nello stesso materiale.
        delivered_types = self.waste_types[list(deliveries.values())]


        # -0.05 a ciascun robot in contatto con altri al momento della valutazione.
        # Si somma al costo temporale e si ripete se il contatto persiste.
        contact_penalties = self._robot_contact_penalties()


        # +10 raccolta e +10 consegna spettano solo al robot autore dell'evento.
        # I dizionari pickups/deliveries contengono solo gli eventi di questo passo:
        # tenere una bottiglia o restare alla stazione non ripaga quei bonus.
        # Totale = raccolta + consegna + team - tempo - contatti + progresso.
        rewards = {
            name: (self.pickup_reward * (name in pickups)
                   + self.delivery_reward * (name in deliveries)
                   + self.team_delivery_reward * np.count_nonzero(delivered_types == self.robot_types[robot])
                   - step_penalty - contact_penalties[name] + approach_rewards[name])
            for robot, name in enumerate(self.robot_names)
        }
        info = {
            'is_success': success, 'pickups': pickups, 'deliveries': deliveries,
            'approach_rewards': approach_rewards,
            'step_penalty': step_penalty,
            'robot_contact_penalties': contact_penalties,
            'loads': self.loads.copy(), 'carriers': self.carriers.copy(),
            'delivered': self.delivered.copy(),
            'delivery_fraction': float(collectible_delivered.mean()),
        }
        return rewards, success, False, info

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
            <geom name="floor" size="{self.arena_half_size} {self.arena_half_size} 0.1" type="plane" material="grass" contype="2" conaffinity="2" friction="0.3 0.005 0.0001"/>"""

        # Keep half a meter between center limits and the ray-visible perimeter.
        # These walls mark the arena without changing contact dynamics.
        edge = self.arena_half_size + 0.05
        extent = self.arena_half_size + 0.1
        for side, position, size in [
            ('east', f'{edge} 0 0.25', f'0.05 {extent} 0.25'),
            ('west', f'{-edge} 0 0.25', f'0.05 {extent} 0.25'),
            ('north', f'0 {edge} 0.25', f'{extent} 0.05 0.25'),
            ('south', f'0 {-edge} 0.25', f'{extent} 0.05 0.25'),
        ]:
            wall = ET.Element('geom', {
                'name': f'boundary_{side}', 'type': 'box', 'pos': position,
                'size': size, 'group': '2', 'contype': '0', 'conaffinity': '0',
                'rgba': '0.4 0.45 0.5 1',
            })
            xml += ET.tostring(wall, encoding='unicode')

        self.robot_radii = {}
        self.robot_heights = {}
        self.bottle_radii_by_name = {}
        for i in range(num_robots):
            body, radius, height = make_body('robot', i, self.robot_mass,
                                             position_limit=self.robot_position_limit, material=self.robot_types[i])
            self.robot_radii[f'agrobot_{i}'] = radius
            self.robot_heights[f'agrobot_{i}'] = height
            xml += ET.tostring(body, encoding='unicode')
        for i in range(self.num_bottles):
            body, radius, _ = make_body('bottle', i, self.bottle_mass, material=self.waste_types[i])
            self.bottle_radii_by_name[f'bottle_{i}'] = radius
            xml += ET.tostring(body, encoding='unicode')

        xml += f"""
            <body name="target" pos="0 0 0.00005">
                <geom name="geom_target" type="cylinder" pos="0 0 0.001" size="{self.target_visual_radius} 0.001" rgba="0.05 0.3 0.95 1" density="0" contype="0" conaffinity="0" />
                <geom name="station_cross_x" type="box" pos="0 0 0.0025" size="{self.target_visual_radius * 0.65} {self.target_visual_radius * 0.14} 0.0004" rgba="1 1 1 1" density="0" contype="0" conaffinity="0" />
                <geom name="station_cross_y" type="box" pos="0 0 0.0026" size="{self.target_visual_radius * 0.14} {self.target_visual_radius * 0.65} 0.0004" rgba="1 1 1 1" density="0" contype="0" conaffinity="0" />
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
