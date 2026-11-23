"""An expressive legacy-style gait, applied only to rendered geometry poses."""

from contextlib import contextmanager

import numpy as np

from masb3_experiments.envs.physical_models import rotation


def _rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class RobotGait:
    """Adapt RobotAgent.update_gait/pose_legs from legacy_collection/agents.py.

    This model has flattened legs instead of the legacy hip/shin body hierarchy.
    The same joint rotations are composed onto each leg geometry for rendering.
    """

    def __init__(self, env):
        self.env = env
        self.body_ids = np.array(list(env.robot_mujoco_body_ids.values()))
        self.qpos_indices = np.array([sensor.qpos_indices for sensor in env.robot_sensors.values()])
        self.yaw_indices = env._mv_qpos_yaw_addr.copy()
        self.geom_ids = np.array([
            [[env.model.geom(f'visual_{i}_dog_{leg}_{part}').id
              for part in ('hip', 'upper', 'knee', 'lower', 'foot')]
             for leg in ('front_left', 'front_right', 'rear_left', 'rear_right')]
            for i in range(len(self.body_ids))
        ])
        self.rest_positions = env.model.geom_pos[self.geom_ids].copy()
        self.rest_matrices = np.array([
            rotation(env.model.geom_quat[geom]) for geom in self.geom_ids.ravel()
        ]).reshape((*self.geom_ids.shape, 3, 3))
        self.reset()

    def reset(self):
        self.gait_phase = np.zeros(len(self.body_ids))
        self.gait_blend = np.zeros(len(self.body_ids))
        self.last_gait_positions = self.env.data.qpos[self.qpos_indices].copy()
        self.last_gait_yaws = self.env.data.qpos[self.yaw_indices].copy()

    def update(self, dt):
        """Keep steps visible at collection speeds, fading out when stopped."""
        positions = self.env.data.qpos[self.qpos_indices]
        distance = np.linalg.norm(positions - self.last_gait_positions, axis=1)
        self.last_gait_positions[:] = positions
        yaws = self.env.data.qpos[self.yaw_indices]
        yaw_delta = yaws - self.last_gait_yaws
        yaw_delta = np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta))
        self.last_gait_yaws[:] = yaws
        # Turning also moves the feet even if the body center stays stationary.
        speed = np.hypot(distance, 0.20 * yaw_delta) / dt
        # Legacy blending assumed 0.35 m/s: at our 0.1 m/s limit it almost
        # suppressed the step. Reach full amplitude already at 0.04 m/s.
        motion = np.clip((speed - 0.002) / 0.038, 0.0, 1.0)
        # A visible minimum cadence avoids a nearly frozen pose at slow speed.
        # The 2 mm/s dead zone prevents jitter from walking while stationary.
        cadence = np.where(speed > 0.002, np.clip(speed / 0.50, 0.352, 0.96), 0.0)
        self.gait_phase = (self.gait_phase + 2 * np.pi * cadence * dt) % (2 * np.pi)
        self.gait_blend += (motion - self.gait_blend) * (-np.expm1(-dt / 0.12))

    def _leg_angles(self):
        # Retain the legacy diagonal trot and IK, with a larger visible step.
        phase = self.gait_phase[:, None] + np.array([0, np.pi, np.pi, 0])
        foot_x = 0.09 * self.gait_blend[:, None] * np.sin(phase)
        foot_z = -0.245 + 0.07 * self.gait_blend[:, None] * np.maximum(0, np.cos(phase))

        upper_squared = 0.065**2 + 0.125**2
        lower_squared = 0.065**2 + 0.12**2
        distance = np.hypot(foot_x, foot_z)
        along = (upper_squared - lower_squared + distance**2) / (2 * distance)
        height = np.sqrt(np.maximum(upper_squared - along**2, 0))
        knee_x = (along * foot_x + height * foot_z) / distance
        knee_z = (along * foot_z - height * foot_x) / distance
        hip = np.arctan2(-0.065, 0.125) - np.arctan2(knee_x, -knee_z)
        knee = np.arctan2(0.065, 0.12) - np.arctan2(foot_x - knee_x, knee_z - foot_z) - hip
        return hip, knee

    @contextmanager
    def pose(self):
        """Pose the displayed legs, restoring physics/sensing geometry on exit.

        Only derived world poses are temporarily changed. Model geometry, mass,
        joints, contact data and simulation state remain untouched.
        """
        data = self.env.data
        original_positions = data.geom_xpos[self.geom_ids].copy()
        original_matrices = data.geom_xmat[self.geom_ids].copy()
        hips, knees = self._leg_angles()
        try:
            for robot, body in enumerate(self.body_ids):
                frame = data.xmat[body].reshape(3, 3)
                for leg in range(4):
                    ids = self.geom_ids[robot, leg]
                    rest = self.rest_positions[robot, leg]
                    hip, knee = rest[0], rest[2]
                    upper_rotation = _rotation_y(hips[robot, leg])
                    lower_rotation = _rotation_y(hips[robot, leg] + knees[robot, leg])
                    new_knee = hip + upper_rotation @ (knee - hip)
                    positions = np.empty_like(rest)
                    positions[:2] = hip + (rest[:2] - hip) @ upper_rotation.T
                    positions[2:] = new_knee + (rest[2:] - knee) @ lower_rotation.T
                    matrices = np.empty((5, 3, 3))
                    matrices[:2] = upper_rotation @ self.rest_matrices[robot, leg, :2]
                    matrices[2:] = lower_rotation @ self.rest_matrices[robot, leg, 2:]
                    data.geom_xpos[ids] = data.xpos[body] + positions @ frame.T
                    data.geom_xmat[ids] = (frame @ matrices).reshape(5, 9)
                    # With the wider step, tilted toes must not enter the floor.
                    foot = ids[-1]
                    foot_frame = data.geom_xmat[foot].reshape(3, 3)
                    sole_height = np.linalg.norm(foot_frame[2] * self.env.model.geom_size[foot])
                    data.geom_xpos[foot, 2] = max(data.geom_xpos[foot, 2], sole_height)
            yield
        finally:
            data.geom_xpos[self.geom_ids] = original_positions
            data.geom_xmat[self.geom_ids] = original_matrices
