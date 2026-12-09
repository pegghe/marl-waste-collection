"""Head rays and robot-relative geometry helpers."""

import numpy as np

from masb3_experiments.envs.raycast import Raycaster


class RobotSensors:
    ray_count = 9
    ray_length = 3
    categories = ('plastic', 'cardboard', 'residual', 'obstacle', 'robot', 'none')

    def __init__(self, env, index):
        self.env = env
        self.body_id = env.model.body(f'robot_{index}').id
        self.sensor_id = env.model.body(f'collection_sensor_{index}').id
        root = self.body_id
        self.geom_ids = np.flatnonzero(env.model.body_rootid[env.model.geom_bodyid] == root)
        # Rendered geometry and collision geometry coincide. The floor is
        # excluded; group 5 temporarily excludes this robot.
        self.raycaster = Raycaster(env.model, env.data, {self.body_id: self.sensor_id},
                                   geomgroup=[0, 0, 1, 0, 0, 0], excluded_geom_ids=self.geom_ids)
        # Nine horizontal rays, evenly spaced across the 120-degree field of view.
        self.raycaster.setup_raycast(self.body_id, self.ray_count, 120)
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
        """Station offset, matching free waste count, load, material one-hot, rays."""
        station = self.local_xy(
            self.env.data.xpos[self.env.target_id, :2]
            - self.env.data.xpos[self.body_id, :2]
        ) / self.env.arena_half_size
        material = self.env.robot_types[self.index]
        remaining = np.count_nonzero((self.env.carriers < 0) & ~self.env.delivered
                                     & (self.env.waste_types == material))
        loaded = float(self.env.loads[self.index] >= 0)
        one_hot = (np.arange(3) == material)
        return np.concatenate((station, [remaining, loaded], one_hot,
                               self.get_ray_observation().ravel())).astype(np.float32)

    def render_rays(self, viewer):
        self.raycaster.render_rays(self.body_id, self.ray_length, viewer, (1, 0.8, 0.05, 1))
