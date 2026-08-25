import os

# headless rendering by default: MuJoCo picks its GL backend when `mujoco` is imported
os.environ.setdefault("MUJOCO_GL", "egl")
