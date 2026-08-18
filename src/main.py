import os
os.environ["MUJOCO_GL"] = "egl"

import imageio
import mujoco
import numpy as np
from PIL import Image


def save_image(pixels, path="output/render.png"):
    Image.fromarray(pixels).save(path)


def save_video(frames, path="output/rollout.mp4", fps=30):
    imageio.mimsave(path, frames, fps=fps)


def main():
    xml = """
    <mujoco>
    <worldbody>
        <light name="top" pos="0 0 1"/>
        <geom name="red_box" type="box" size=".2 .2 .2" rgba="1 0 0 1"/>
        <geom name="green_sphere" pos=".2 .2 .2" size=".1" rgba="0 1 0 1"/>
    </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    with mujoco.Renderer(model) as renderer:
        mujoco.mj_forward(model, data)
        renderer.update_scene(data)

        save_image(renderer.render())


def main_video():
    xml = """
    <mujoco>
    <worldbody>
        <light name="top" pos="0 0 1"/>
        <body name="box_and_sphere" euler="0 0 -30">
        <joint name="swing" type="hinge" axis="1 -1 0" pos="-.2 -.2 -.2"/>
        <geom name="red_box" type="box" size=".2 .2 .2" rgba="1 0 0 1"/>
        <geom name="green_sphere" pos=".2 .2 .2" size=".1" rgba="0 1 0 1"/>
        </body>
    </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # enable joint visualization option:
    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True

    duration = 3.8  # (seconds)
    framerate = 60  # (Hz)

    # Simulate and display video.
    frames = []
    mujoco.mj_resetData(model, data)
    with mujoco.Renderer(model) as renderer:
        while data.time < duration:
            mujoco.mj_step(model, data)
            if len(frames) < data.time * framerate:
                renderer.update_scene(data, scene_option=scene_option)
                pixels = renderer.render()
                frames.append(pixels)

    save_video(frames, fps=framerate)