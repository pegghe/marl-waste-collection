"""Legacy head rays and 76-value sorting observation for multibottle robots."""

import numpy as np

from masb3_experiments.envs.raycast import Raycaster


class RobotSensors:
    ray_count = 9
    ray_length = 2.0
    categories = ('plastic', 'cardboard', 'residual', 'obstacle', 'robot', 'none')
    observation_size = 76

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
        self.detected_type = -1
        self.specialization = 0  # Every current waste item is plastic.

    def update(self, remember=True):
        ids, distances = self.raycaster.perform_raycast(self.body_id, self.ray_length)
        self.ray_geomids[:] = ids
        self.ray_distances[:] = distances
        self.ray_types.fill(5)
        hits = ids >= 0
        self.ray_types[hits] = self.env.ray_geom_types[ids[hits]]
        seen = self.ray_types[self.ray_types < 3]
        if remember and seen.size:
            self.detected_type = int(seen[0])

    def get_ray_observation(self):
        observation = np.zeros((self.ray_count, 7), dtype=np.float32)
        observation[:, 0] = np.where(self.ray_distances < 0, self.ray_length,
                                      self.ray_distances) / self.ray_length
        observation[np.arange(self.ray_count), 1 + self.ray_types] = 1
        return observation

    def get_observation(self):
        position = self.env.data.qpos[self.qpos_indices]
        return np.concatenate((
            position,
            self.env.data.qvel[self.qvel_indices],
            self.env.data.xpos[self.env.target_id, :2] - position,
            [1],  # No drone/wait gate in the pushing task.
            [self.specialization == kind for kind in range(3)],
            [self.detected_type == kind for kind in range(3)],
            self.get_ray_observation().ravel(),
        )).astype(np.float32)

    def render_rays(self, viewer):
        self.raycaster.render_rays(self.body_id, self.ray_length, viewer, (1, 0.8, 0.05, 1))
