"""Build compound rigid bodies from the same primitives used for rendering."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


ASSETS = Path(__file__).parent / 'assets'

# Separate bits exclude leg/bottle and leg/leg pairs; bit 1 keeps body contacts.
LEG_CONTYPE, LEG_CONAFFINITY = 4, 1
BOTTLE_CONTYPE, BOTTLE_CONAFFINITY = 8, 9


def vector(element, name, default):
    return np.fromstring(element.get(name, default), sep=' ')


def rotation(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def values(array):
    return ' '.join(f'{value:.12g}' for value in array)


def flatten(template, index):
    """Flatten fixed decorative links so MuJoCo computes one compound inertia."""
    source = ET.fromstring((ASSETS / template).read_text().format(i=index))
    source.set('pos', '0 0 0')
    geoms, sensors = [], []

    def visit(body, position, quaternion, is_leg=False):
        is_leg = is_leg or body.get('name', '').endswith('_leg')
        local = vector(body, 'quat', '1 0 0 0')
        local /= np.linalg.norm(local)
        point = position + rotation(quaternion) @ vector(body, 'pos', '0 0 0')
        orientation = np.empty(4)
        mujoco.mju_mulQuat(orientation, quaternion, local)
        if body.get('name', '').endswith('head_sensor'):
            sensors.append(ET.Element('body', {'name': body.get('name'),
                                             'pos': values(point), 'quat': values(orientation)}))
        for original in body.findall('geom'):
            geom = ET.Element('geom', original.attrib)
            if 'fromto' in geom.attrib:
                endpoints = vector(geom, 'fromto', '').reshape(2, 3)
                geom.set('fromto', values((endpoints @ rotation(orientation).T + point).ravel()))
            else:
                geom.set('pos', values(point + rotation(orientation) @ vector(geom, 'pos', '0 0 0')))
                result = np.empty(4)
                mujoco.mju_mulQuat(result, orientation, vector(geom, 'quat', '1 0 0 0'))
                geom.set('quat', values(result))
            geom.set('group', '2')
            contype, conaffinity = (LEG_CONTYPE, LEG_CONAFFINITY) if is_leg else (1, 1)
            if template != 'robot.xml':
                contype, conaffinity = BOTTLE_CONTYPE, BOTTLE_CONAFFINITY
            geom.set('contype', str(contype))
            geom.set('conaffinity', str(conaffinity))
            geom.set('condim', '3')
            geom.set('solref', '0.02 1')
            geoms.append(geom)
        for child in body.findall('body'):
            visit(child, point, orientation, is_leg)

    visit(source, np.zeros(3), np.array([1., 0, 0, 0]))
    return geoms, sensors


def volume(geom):
    size = vector(geom, 'size', '')
    kind = geom.get('type')
    if kind == 'box':
        return 8 * np.prod(size)
    if kind == 'ellipsoid':
        return 4 * np.pi * np.prod(size) / 3
    if kind == 'sphere':
        return 4 * np.pi * size[0]**3 / 3
    if kind == 'cylinder':
        return 2 * np.pi * size[0]**2 * size[1]
    if kind == 'capsule':
        endpoints = vector(geom, 'fromto', '').reshape(2, 3)
        return np.pi * size[0]**2 * np.linalg.norm(endpoints[1] - endpoints[0]) + 4 * np.pi * size[0]**3 / 3
    raise ValueError(f'Unsupported collision primitive: {kind}')


def bounds(geom):
    size = vector(geom, 'size', '')
    kind = geom.get('type')
    if 'fromto' in geom.attrib:
        endpoints = vector(geom, 'fromto', '').reshape(2, 3)
        return endpoints.min(axis=0) - size[0], endpoints.max(axis=0) + size[0]
    position = vector(geom, 'pos', '0 0 0')
    matrix = rotation(vector(geom, 'quat', '1 0 0 0'))
    if kind == 'box':
        extent = np.abs(matrix) @ size
    elif kind == 'ellipsoid':
        extent = np.sqrt(matrix**2 @ size**2)
    elif kind == 'sphere':
        extent = np.full(3, size[0])
    else:  # Cylinder support along each world axis.
        extent = np.abs(matrix[:, 2]) * size[1] + size[0] * np.sqrt(np.sum(matrix[:, :2]**2, axis=1))
    return position - extent, position + extent


def make_body(kind, index, mass, position_limit=3.5, material=0):
    template = 'robot.xml' if kind == 'robot' else 'bottle.xml'
    if kind != 'robot' and material == 1:
        template = 'cardboard.xml'
    elif kind != 'robot' and material == 2:
        template = 'trash_bag.xml'
    geoms, sensors = flatten(template, index)
    volumes = np.array([volume(geom) for geom in geoms])
    minimum = min(bounds(geom)[0][2] for geom in geoms)
    height = -minimum  # Lowest visible/collision point rests on the floor.
    radius = max(np.linalg.norm(np.maximum(np.abs(bounds(geom)[0][:2]),
                                          np.abs(bounds(geom)[1][:2]))) for geom in geoms)
    body = ET.Element('body', {'name': f'{kind}_{index}', 'pos': f'0 0 {height:.12g}'})
    if kind == 'robot':
        for axis, direction in [('x', '1 0 0'), ('y', '0 1 0')]:
            ET.SubElement(body, 'joint', {
                'name': f'robot_{index}_slide_{axis}', 'type': 'slide', 'axis': direction,
                'damping': '2', 'frictionloss': str(0.3 * mass * 9.81),
                'limited': 'true', 'range': f'{-position_limit} {position_limit}',
            })
        ET.SubElement(body, 'joint', {'name': f'robot_{index}_yaw', 'type': 'hinge',
                                     'axis': '0 0 1', 'damping': '0.02'})
    else:
        # An available bottle stays still; pickup moves this same body with its carrier.
        body.set('mocap', 'true')
    for geom, share in zip(geoms, volumes / volumes.sum()):
        if kind == 'robot' and material in (1, 2) and geom.get('name', '').endswith(('_torso', '_head', '_upper')):
            geom.set('rgba', {1: '0.10 0.35 0.95 1', 2: '0.10 0.70 0.20 1'}[material])
        geom.set('mass', f'{mass * share:.12g}')
        if kind != 'robot' and material == 2:
            # Bags remain ray-visible and collectible without blocking robots.
            geom.set('contype', '0')
            geom.set('conaffinity', '0')
        geom.set('friction', '0.6 0.005 0.0001' if kind == 'robot' else '0.3 0.005 0.0001')
        body.append(geom)
    body.extend(sensors)
    if kind == 'robot':
        # Horizontal sensing plane through the middle of ground bottles.
        ET.SubElement(body, 'body', {'name': f'collection_sensor_{index}',
                                   'pos': f'0.35 0 {0.09 - height:.12g}'})
        ET.SubElement(body, 'body', {'name': f'direction_indicator_{index}', 'pos': '0.35 0 0.19'})
    return body, radius, height
