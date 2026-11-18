"""Camera callbacks for Gymnasium viewers using MuJoCo's newer camera API."""

from types import MethodType

import glfw
import mujoco
from packaging.version import Version


def _cursor_pos_callback(self, window, xpos, ypos):
    if not (self._button_left_pressed or self._button_right_pressed):
        return

    shift = (
        glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
        or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
    )
    if self._button_right_pressed:
        action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
    else:
        action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V

    x, y = int(self._scale * xpos), int(self._scale * ypos)
    width, height = glfw.get_framebuffer_size(window)
    if width > 0 and height > 0:
        mujoco.mjv_moveCamera(
            self.model, action,
            (x - self._last_mouse_x) / width,
            (y - self._last_mouse_y) / height,
            self.cam,
        )
    self._last_mouse_x, self._last_mouse_y = x, y


def _scroll_callback(self, window, x_offset, y_offset):
    mujoco.mjv_moveCamera(
        self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * y_offset, self.cam
    )


def ensure_camera_compatibility(viewer):
    """Install per-viewer callbacks; MuJoCo 3.11 removed the scene argument.

    Leave older MuJoCo installations on Gymnasium's original callbacks.
    Register with GLFW as well, since it retains the original bound methods.
    """
    if Version(mujoco.__version__) < Version("3.11.0"):
        return
    if getattr(viewer, "_masb3_camera_compatibility", False):
        return
    viewer._cursor_pos_callback = MethodType(_cursor_pos_callback, viewer)
    viewer._scroll_callback = MethodType(_scroll_callback, viewer)
    glfw.set_cursor_pos_callback(viewer.window, viewer._cursor_pos_callback)
    glfw.set_scroll_callback(viewer.window, viewer._scroll_callback)
    viewer._masb3_camera_compatibility = True
