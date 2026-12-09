import math
import numpy as np


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def mat4_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def mat4_scale(sx: float, sy: float, sz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = sx
    m[1, 1] = sy
    m[2, 2] = sz
    return m


def mat4_rot_x(rad: float) -> np.ndarray:
    c = math.cos(rad)
    s = math.sin(rad)
    m = np.eye(4, dtype=np.float32)
    m[1, 1] = c
    m[1, 2] = -s
    m[2, 1] = s
    m[2, 2] = c
    return m


def mat4_rot_y(rad: float) -> np.ndarray:
    c = math.cos(rad)
    s = math.sin(rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def mat4_rot_z(rad: float) -> np.ndarray:
    c = math.cos(rad)
    s = math.sin(rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 1] = -s
    m[1, 0] = s
    m[1, 1] = c
    return m


def mat4_perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    nf = 1.0 / (near - far)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (far + near) * nf
    m[2, 3] = 2.0 * far * near * nf
    m[3, 2] = -1.0
    return m


def mat4_ortho(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    rl = 1.0 / max(right - left, 1e-6)
    tb = 1.0 / max(top - bottom, 1e-6)
    fn = 1.0 / max(far - near, 1e-6)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 2.0 * rl
    m[1, 1] = 2.0 * tb
    m[2, 2] = -2.0 * fn
    m[0, 3] = -(right + left) * rl
    m[1, 3] = -(top + bottom) * tb
    m[2, 3] = -(far + near) * fn
    m[3, 3] = 1.0
    return m


def mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    fn = float(np.linalg.norm(f))
    if fn < 1e-8:
        f = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:
        f = f / fn

    s = np.cross(f, up)
    sn = float(np.linalg.norm(s))
    if sn < 1e-8:
        s = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        s = s / sn

    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def plane_model(pos: np.ndarray, yaw: float, pitch: float, roll: float, nose_fix_yaw: float = 0.0) -> np.ndarray:
    t = mat4_translate(float(pos[0]), float(pos[1]), float(pos[2]))
    r = mat4_rot_y(yaw) @ mat4_rot_x(-pitch) @ mat4_rot_z(-roll) @ mat4_rot_y(nose_fix_yaw)
    return t @ r