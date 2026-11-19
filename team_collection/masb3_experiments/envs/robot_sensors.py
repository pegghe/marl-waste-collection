"""Head rays and fixed-size, robot-relative collection observations."""

import numpy as np

from masb3_experiments.envs.raycast import Raycaster


class RobotSensors:
    ray_count = 9
    ray_length = 2.0
    categories = ('plastic', 'cardboard', 'residual', 'obstacle', 'robot', 'none')

    def __init__(self, env, index):
        self.env = env
        self.body_id = env.model.body(f'robot_{index}').id
        self.sensor_id = env.model.body(f'visual_{index}_robot_head_sensor').id
        root = self.body_id
        self.geom_ids = np.flatnonzero(env.model.body_rootid[env.model.geom_bodyid] == root)
        # Rendered geometry and collision geometry coincide. The floor is
        # excluded; group 5 temporarily excludes this robot.
        self.raycaster = Raycaster(env.model, env.data, {self.body_id: self.sensor_id},
                                   geomgroup=[0, 0, 1, 0, 0, 0], excluded_geom_ids=self.geom_ids)
        directions = np.array([
            [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)]
            for pitch in np.deg2rad([0, 15, 30])
            for yaw in np.deg2rad([-60, 0, 60])
        ])
        self.raycaster.setup_raycast(self.body_id, self.ray_count, 120, local_directions=directions)
        self.ray_geomids = np.full(self.ray_count, -1, dtype=np.int32)
        self.ray_distances = np.full(self.ray_count, -1.0)
        self.ray_types = np.full(self.ray_count, 5, dtype=np.int32)
        joints = [env.model.joint(f'robot_{index}_slide_{axis}').id for axis in ('x', 'y')]
        self.qpos_indices = env.model.jnt_qposadr[joints]
        self.qvel_indices = env.model.jnt_dofadr[joints]
        joint = env.model.joint(f'robot_{index}_yaw').id
        self.yaw_velocity_index = env.model.jnt_dofadr[joint]
        self.index = index

    def update(self):
        ids, distances = self.raycaster.perform_raycast(self.body_id, self.ray_length)
        self.ray_geomids[:] = ids
        self.ray_distances[:] = distances
        self.ray_types.fill(5)
        hits = ids >= 0
        self.ray_types[hits] = self.env.ray_geom_types[ids[hits]]

    def get_ray_observation(self):
        observation = np.zeros((self.ray_count, 7), dtype=np.float32)
        observation[:, 0] = np.where(self.ray_distances < 0, self.ray_length,
                                      self.ray_distances) / self.ray_length
        observation[np.arange(self.ray_count), 1 + self.ray_types] = 1
        return observation

    def local_xy(self, vector):
        # Row-vector form of the inverse robot rotation; valid for vectors or tables.
        frame = self.env.data.xmat[self.body_id].reshape(3, 3)[:2, :2]
        return np.asarray(vector) @ frame

    def get_observation(self):
        env = self.env
        position = env.data.qpos[self.qpos_indices]
        own = [*self.local_xy(env.data.qvel[self.qvel_indices]),
               env.data.qvel[self.yaw_velocity_index], env.loads[self.index] >= 0]
        station = self.local_xy(env.data.xpos[env.target_id, :2] - position)
        bottles = np.zeros((env.max_bottles, 6))
        for bottle in np.flatnonzero(env.known_bottles):
            carried = env.carriers[bottle] >= 0
            delivered = env.delivered[bottle]
            bottles[bottle, 0] = 1
            if not delivered:
                xy = env.data.mocap_pos[env.bottle_mocap_ids[bottle], :2]
                bottles[bottle, 1:3] = self.local_xy(xy - position)
            bottles[bottle, 3:] = [not carried and not delivered, carried, delivered]
        peers = np.zeros((env.max_agents - 1, 6))
        row = 0
        for index, name in enumerate(env.robot_names):
            if index == self.index:
                continue
            sensor = env.robot_sensors[name]
            peers[row] = [1, *self.local_xy(env.data.qpos[sensor.qpos_indices] - position),
                          *self.local_xy(env.data.qvel[sensor.qvel_indices]), env.loads[index] >= 0]
            row += 1
        return np.concatenate((own, station, bottles.ravel(), peers.ravel(),
                               self.get_ray_observation().ravel())).astype(np.float32)

    def render_rays(self, viewer):
        self.raycaster.render_rays(self.body_id, self.ray_length, viewer, (1, 0.8, 0.05, 1))
