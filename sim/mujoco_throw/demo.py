"""Render the current and optimized swing side by side. Usage: python demo.py OUT.gif [R] [gz] [release_error_s]"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as an
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from env import CLASSES, Noise, rollout
from model import build_xml
from optimize import optimize, solve_speed
from swing import q_deg

out = sys.argv[1]; R = float(sys.argv[2]) if len(sys.argv) > 2 else 1.45
gz = float(sys.argv[3]) if len(sys.argv) > 3 else -0.02; err = float(sys.argv[4]) if len(sys.argv) > 4 else -0.06
o = CLASSES["can"]; k = o.k(); FPS, SLOW = 20, 3


def frames(sw):
    res = rollout(sw, R, gz, Noise(dt_rel=err), record=True)
    m = mujoco.MjModel.from_xml_string(build_xml(o.shape, o.r, o.length, o.mass, ground_z=min(gz-.38, 0)-.004)); d = mujoco.MjData(m)
    d.mocap_pos[0] = (R, 0, gz); ren = mujoco.Renderer(m, 360, 480); cam = mujoco.MjvCamera()
    cam.lookat[:] = (.45, 0, .45); cam.distance, cam.azimuth, cam.elevation = 2.9, 90, -8
    t_rel = sw.u_rel*sw.T + err; tr = res["traj"]; ims = []
    for t in np.arange(0, t_rel + 1.1, 1/(FPS*SLOW)):
        d.qpos[:6] = np.radians(q_deg(sw, t/sw.T, j1=0.0)); mujoco.mj_kinematics(m, d)
        if t < t_rel:
            d.qpos[6:9] = d.site("com").xpos; d.qpos[9:13] = (np.sqrt(.5), np.sqrt(.5), 0, 0)
        else:
            d.qpos[6:13] = tr[min(np.searchsorted(tr[:, 0], t-t_rel), len(tr)-1), 1:]
        mujoco.mj_forward(m, d); ren.update_scene(d, cam); ims.append(ren.render().copy())
    ren.close()
    return ims, res["result"]


A = [frames(s) for s in (solve_speed(R, gz, k), optimize(R, gz, k))]
n = max(len(a[0]) for a in A); fig, ax = plt.subplots(1, 2, figsize=(8, 3.3)); fig.subplots_adjust(0, 0, 1, .9, .01)
hs = []
for a, (im, r), name in zip(ax, A, ("current swing", "optimized swing")):
    a.axis("off"); a.set_title(f"{name}, release {err*1000:+.0f} ms: {r}", fontsize=11); hs.append(a.imshow(im[0]))
ani = an.FuncAnimation(fig, lambda i: [h.set_data(a[0][min(i, len(a[0])-1)]) for h, a in zip(hs, A)] and hs, frames=n)
ani.save(out, writer="pillow", fps=FPS, dpi=100); fig.savefig(out.rsplit(".", 1)[0] + "_last.png", dpi=80)
print([a[1] for a in A], n)
