"""Load the SO101 arm (MJCF from TheRobotStudio/SO-ARM100) in MuJoCo and render it."""

import os

os.environ["MUJOCO_GL"] = "egl"

import imageio
import mujoco
import numpy as np
from PIL import Image

SCENE = "assets/so101/scene.xml"


def load():
    model = mujoco.MjModel.from_xml_path(SCENE)
    return model, mujoco.MjData(model)


def describe(model):
    joints = [model.joint(i).name for i in range(model.njnt)]
    actuators = [model.actuator(i).name for i in range(model.nu)]
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} nbody={model.nbody}")
    print("joints:", joints)
    print("actuators:", actuators)
    print("ctrlrange:\n", model.actuator_ctrlrange[: model.nu])


def camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(mujoco.MjModel.from_xml_path(SCENE), cam)
    cam.lookat[:] = [0.0, 0.0, 0.15]
    cam.distance = 0.8
    cam.azimuth = 140.0
    cam.elevation = -20.0
    return cam


def render_still(path="output/so101.png"):
    model, data = load()
    describe(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=camera())
        Image.fromarray(renderer.render()).save(path)
    print("wrote", path)


def rollout(path="output/so101.mp4", duration=5.0, framerate=30):
    """Sweep every joint with a slow sine to check actuators and contacts."""
    model, data = load()
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    mid, amp = (lo + hi) / 2, (hi - lo) / 2 * 0.6

    frames = []
    cam = camera()
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        while data.time < duration:
            phase = 2 * np.pi * data.time / duration + np.arange(model.nu) * 0.7
            data.ctrl[:] = mid + amp * np.sin(phase)
            mujoco.mj_step(model, data)
            if len(frames) < data.time * framerate:
                renderer.update_scene(data, camera=cam)
                frames.append(renderer.render())

    imageio.mimsave(path, frames, fps=framerate)
    print(f"wrote {path} ({len(frames)} frames, dt={model.opt.timestep})")


if __name__ == "__main__":
    render_still()
    rollout()
