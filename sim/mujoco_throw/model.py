"""MJCF generation: E0509 arm (URDF kinematics/inertia, primitive shapes), object and open bins."""
from __future__ import annotations

import math

# doosan-robot2 (dade65d) dsr_description2/urdf/e0509.urdf: pos, rpy, mass, com, inertia(xx yy zz xy xz yz), effort
_LINKS = (
    ((0, 0, .2045), (0, 0, 0), 5.75, (1e-6, .049633, -.049635), (.046214, .032573, .030999, 1.4982e-5, 1.281e-5, -.013997), 194),
    ((0, 0, 0), (0, -math.pi/2, -math.pi/2), 3.461, (.18647, 0, .17311), (.012039, .091203, .094721, 7.7771e-6, 3.7559e-6, 3.1825e-6), 194),
    ((.373, 0, 0), (0, 0, math.pi/2), 4.582, (1.2e-5, -.02919, .062355), (.032606, .024211, .019284, 6.548e-6, -6.9939e-7, -.0079929), 194),
    ((0, -.373, 0), (math.pi/2, 0, 0), 2.207, (4e-6, .095573, -.12813), (.03547, .030841, .019615, 8.0794e-6, 7.9905e-6, -.011996), 66),
    ((0, 0, 0), (-math.pi/2, 0, 0), 3.545, (-3e-6, -.038009, .043841), (.023526, .018415, .014249, 9.9368e-6, 7.6673e-6, -.0059939), 66),
    ((0, -.1725, 0), (math.pi/2, 0, 0), .721, (5.4e-5, -1.14e-4, -.032091), (.0048272, .0046772, .0079424, 5.6302e-6, 5.5274e-6, 3.9598e-6), 66),
)
EFFORT_NM = tuple(l[5] for l in _LINKS)
_SHAPES = (
    '<geom class="arm" type="capsule" fromto="0 0 -.15 0 0 0" size=".06"/>',
    '<geom class="arm" type="capsule" fromto="0 0 .12 .373 0 .12" size=".05"/>',
    '<geom class="arm" type="capsule" fromto="0 0 .12 0 0 0" size=".05"/>',
    '<geom class="arm" type="capsule" fromto="0 0 -.33 0 0 0" size=".042"/>',
    '<geom class="arm" type="sphere" size=".05"/>',
    '<geom class="arm" type="cylinder" fromto="0 0 -.10 0 0 0" size=".038"/>',
)
BIN_HALF, BIN_DEPTH, WALL = 0.125, 0.380, 0.0015


def _quat(r: float, p: float, y: float) -> str:
    cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (r, p, y) for f in (math.cos, math.sin))
    return (f"{cr*cp*cy+sr*sp*sy} {sr*cp*cy-cr*sp*sy} {cr*sp*cy+sr*cp*sy} {cr*cp*sy-sr*sp*cy}")


def _arm_xml() -> str:
    out, close = "", ""
    for i, ((x, y, z), rpy, m, c, I, _e) in enumerate(_LINKS):
        out += (f'<body name="link_{i+1}" pos="{x} {y} {z}" quat="{_quat(*rpy)}">'
                f'<inertial mass="{m}" pos="{c[0]} {c[1]} {c[2]}" fullinertia="{" ".join(map(str, I))}"/>'
                f'<joint name="j{i+1}" axis="0 0 1"/>{_SHAPES[i]}')
        close += "</body>"
    # RH-P12-RN(A) 0.5 kg (ROBOTIS data) + D455F with bracket, assumed 0.15 kg
    out += ('<body name="gripper"><inertial mass=".65" pos="0 .01 .06" diaginertia=".0012 .0012 .0006"/>'
            '<geom class="arm" type="box" pos="0 0 .05" size=".05 .03 .05" rgba=".2 .2 .2 1"/>'
            '<geom class="arm" name="f1" type="box" pos="0 .04 .13" size=".012 .007 .035" rgba=".2 .2 .2 1"/>'
            '<geom class="arm" name="f2" type="box" pos="0 -.04 .13" size=".012 .007 .035" rgba=".2 .2 .2 1"/>'
            '</body><site name="com" pos="0 0 .188"/>')
    return out + close


def _bin_xml(i: int, rgba: str) -> str:
    h, d, w = BIN_HALF, BIN_DEPTH / 2, WALL
    walls = "".join(
        f'<geom class="wall" pos="{x} {y} {-d}" size="{sx} {sy} {d}" rgba="{rgba}"/>'
        for x, y, sx, sy in ((h+w, 0, w, h+2*w), (-h-w, 0, w, h+2*w), (0, h+w, h, w), (0, -h-w, h, w)))
    return (f'<body name="bin_{i}" mocap="true" pos="0 {10+i} 0">{walls}'
            f'<geom class="bfloor" pos="0 0 {-2*d-w}" size="{h+2*w} {h+2*w} {w}" rgba="{rgba}"/></body>')


def _obj_xml(shape: str, r: float, length: float, mass: float) -> str:
    size = f"{r}" if shape == "sphere" else f"{r} {length/2}"
    if shape == "sphere":
        I = [0.5 * mass * r * r] * 3
    else:  # thin shell-like cylinder
        Ia = 0.85 * mass * r * r
        It = mass * (0.5 * r * r + length * length / 12)
        I = [It, It, Ia]
    return (f'<body name="obj" pos="0 0 3"><freejoint/><inertial mass="{mass}" pos="0 0 0" diaginertia="{I[0]} {I[1]} {I[2]}"/>'
            f'<geom name="obj" class="obj" type="{shape}" size="{size}"/></body>')


def build_xml(shape="cylinder", r=0.0265, length=0.09, mass=0.012, n_bins=1, arm=True, ground_z=-0.45,
              wall_zeta=0.25, floor_zeta=0.45, mu=0.4, dt=0.0005) -> str:
    colors = ("0.2 0.5 1 .35", "1 .6 .1 .35", ".4 .7 .3 .35")
    bins = "".join(_bin_xml(i, colors[i % 3]) for i in range(n_bins))
    return f"""<mujoco><compiler angle="radian"/>
<option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast" density="0" viscosity="0"/>
<visual><global offwidth="960" offheight="720"/><headlight ambient=".4 .4 .4"/></visual>
<default><default class="arm"><geom contype="0" conaffinity="0" rgba=".85 .87 .9 1"/></default>
<default class="wall"><geom type="box" contype="2" conaffinity="1" friction="{mu} .005 .0001" solref=".004 {wall_zeta}"/></default>
<default class="bfloor"><geom type="box" contype="2" conaffinity="1" friction="{mu} .005 .0001" solref=".004 {floor_zeta}"/></default>
<default class="obj"><geom contype="1" conaffinity="2" friction="{mu} .005 .0001" solref=".004 {wall_zeta}" rgba=".9 .2 .2 1"/></default></default>
<worldbody><light pos="0 0 4" dir="0 0 -1"/>
<geom name="ground" type="plane" pos="0 0 {ground_z}" size="5 5 .1" contype="2" conaffinity="1" rgba=".75 .75 .75 1"/>
{'<geom class="arm" type="cylinder" pos="0 0 .05" size=".07 .05"/>' + _arm_xml() if arm else ''}
{_obj_xml(shape, r, length, mass)}{bins}</worldbody></mujoco>"""
