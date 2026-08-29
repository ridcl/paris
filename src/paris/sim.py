"""SO-101 tabletop scene in MuJoCo: scene assembly, cameras, observations, and IK.

Shared by the SmolVLA inference demo (`paris.example`) and the scripted demo collector
(`paris.training.collect`). Run `scripts/download_assets.py` first to populate `assets/`.

Conventions (they match LeRobot's SO-101, so recorded data is directly comparable):
  * joint values and actions are **degrees**, ordered as `JOINTS`;
  * the gripper is 0..100 in LeRobot, which is also 0..100 degrees of jaw travel here;
  * one action per 1/`FPS` s, i.e. `steps_per_action()` MuJoCo steps.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from paris import vla

SCENE = "assets/so101/scene.xml"
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ARM_JOINTS = JOINTS[:5]
CAMERAS = ("front", "side", "wrist")  # smolvla_base was trained with three views
FPS = 30  # SO100/SO101 datasets are recorded at 30 Hz
RENDER_SIZE = 256  # what those datasets store; `resize_with_pad` takes it to 512
HOME_DEG = (0.0, -40.0, 60.0, 40.0, 0.0, 20.0)
LIFT_SUCCESS_Z = 0.06  # cube centre height that counts as "picked up"

# Centre of the jaw opening and a point 5 cm back along the gripper's pointing axis, both in
# the `gripper` body frame. Derived by placing marker spheres at candidate offsets and
# rendering: at -0.060 the marker sits at the base of the V, at -0.090 it is past the tips.
GRASP_LOCAL = (0.0, 0.0, -0.070)
BACK_LOCAL = (0.0, 0.0, -0.020)

# Fingertip gap as a function of the gripper angle, measured on this MJCF: the jaws bottom
# out 16.8 mm apart at 0 deg and open ~1.42 mm per degree.
GAP_CLOSED_MM = 16.8
GAP_PER_DEG_MM = 1.42

# MuJoCo collides meshes as convex hulls, so the jaws grip through a filled-in "V" that
# squeezes an object outwards. It holds long enough to lift, but a held object creeps out
# over ~1 s. Sphere pads, flat box pads, extra friction, harder squeezing, and torsional
# friction were all measured and all made it worse, so the jaws stay stock; the demo episode
# ends at the lift instead. A real fix means authoring jaw collision geometry (as Menagerie
# does for the SO-100) - see the notes in `paris.training.collect`.
JAW_FRICTION = (2.5, 0.05, 0.001)


def gripper_deg_for_gap(gap_mm: float) -> float:
    """Gripper angle whose fingertip gap is `gap_mm` (clamped to the joint's range)."""
    return float(np.clip((gap_mm - GAP_CLOSED_MM) / GAP_PER_DEG_MM, -5.0, 95.0))


def build_scene(
    cube_xy: tuple[float, float] = (0.22, 0.0), cube_side: float = 0.025
) -> mujoco.MjModel:
    """SO-101 + a graspable cube + three cameras + the IK sites, assembled in memory."""
    spec = mujoco.MjSpec.from_file(SCENE)

    # an immobile body for the fixed cameras to aim at (cameras can only target bodies)
    spec.worldbody.add_body(name="workspace", pos=[0.15, 0.0, 0.08])

    half = cube_side / 2
    cube = spec.worldbody.add_body(name="cube", pos=[cube_xy[0], cube_xy[1], half])
    cube.add_freejoint()
    cube.add_geom(
        name="cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half, half, half],
        rgba=[0.85, 0.15, 0.15, 1.0],
        mass=0.02,
        friction=[1.5, 0.02, 0.001],
    )

    target = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    spec.worldbody.add_camera(
        name="front",
        pos=[0.45, 0.0, 0.22],
        fovy=50,
        mode=target,
        targetbody="workspace",
    )
    spec.worldbody.add_camera(
        name="side",
        pos=[0.15, -0.42, 0.25],
        fovy=50,
        mode=target,
        targetbody="workspace",
    )
    gripper = spec.body("gripper")
    gripper.add_camera(
        name="wrist",
        pos=[0.0, -0.08, 0.06],
        fovy=75,
        mode=target,
        targetbody="moving_jaw_so101_v1",
    )
    for body_name in ("gripper", "moving_jaw_so101_v1"):
        for geom in spec.body(body_name).geoms:
            geom.friction = list(JAW_FRICTION)

    gripper.add_site(name="grasp", pos=list(GRASP_LOCAL))
    gripper.add_site(name="grasp_back", pos=list(BACK_LOCAL))

    # grasping needs a friction cone that resists slip; the shipped scene uses the defaults
    spec.option.impratio = 10.0
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    return spec.compile()


def joint_addresses(model: mujoco.MjModel) -> list[int]:
    return [model.joint(name).qposadr[0] for name in JOINTS]


def arm_dofs(model: mujoco.MjModel) -> list[int]:
    return [model.joint(name).dofadr[0] for name in ARM_JOINTS]


def joint_limits_deg(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    ranges = np.rad2deg([model.joint(name).range for name in JOINTS])
    return ranges[:, 0], ranges[:, 1]


def steps_per_action(model: mujoco.MjModel) -> int:
    return round((1 / FPS) / model.opt.timestep)


def reset(model: mujoco.MjModel, data: mujoco.MjData, qpos_deg=HOME_DEG) -> None:
    """Put the arm at a joint configuration and let the controller hold it there."""
    mujoco.mj_resetData(model, data)
    adr = joint_addresses(model)
    data.qpos[adr] = np.deg2rad(qpos_deg)
    data.ctrl[:] = np.deg2rad(qpos_deg)
    mujoco.mj_forward(model, data)


def place_cube(
    model: mujoco.MjModel, data: mujoco.MjData, cube_xy, cube_side: float
) -> None:
    """Drop the cube at `cube_xy`, upright and at rest."""
    adr = model.jnt_qposadr[model.body("cube").jntadr[0]]
    data.qpos[adr : adr + 3] = [cube_xy[0], cube_xy[1], cube_side / 2]
    data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def state_deg(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    return np.rad2deg(data.qpos[joint_addresses(model)])


def cube_pos(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    adr = model.jnt_qposadr[model.body("cube").jntadr[0]]
    return np.array(data.qpos[adr : adr + 3])


def apply_action(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    action_deg: np.ndarray,
    steps: int | None = None,
) -> None:
    """Hold `action_deg` as the position target for one control period."""
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    data.ctrl[:] = np.clip(np.deg2rad(action_deg), lo, hi)
    for _ in range(steps if steps is not None else steps_per_action(model)):
        mujoco.mj_step(model, data)


def render_frames(
    model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer
) -> np.ndarray:
    """Raw uint8 frames [n_cam, H, W, 3]. Data collection needs only these."""
    frames = []
    for camera in CAMERAS:
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render())
    return np.stack(frames)


def observe(
    model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer
) -> tuple[list[jax.Array], np.ndarray, np.ndarray]:
    """Render the cameras into SmolVLA inputs. Returns (images, state_deg, raw uint8 frames)."""
    frames = render_frames(model, data, renderer)
    return images_from_frames(frames), state_deg(model, data), frames


def images_from_frames(frames: np.ndarray) -> list[jax.Array]:
    """Recreate the model inputs from stored uint8 frames [n_cam, H, W, 3]."""
    out = []
    for frame in frames:
        img = jnp.asarray(frame.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
        out.append(vla.resize_with_pad(img, 512, 512) * 2.0 - 1.0)
    return out


def rollout(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    policy,
    *,
    chunks: int = 2,
    execute: int = 50,
    key: jax.Array | None = None,
    record: bool = True,
) -> dict:
    """Run a closed-loop episode: observe, ask `policy` for a chunk, execute part of it.

    `policy` is any callable `(images, state_deg, key) -> [chunk, 6] degrees`, i.e. the
    interface `paris.policy.Policy` implements. `execute` actions of each chunk are applied
    before re-planning from a fresh observation, so `execute == chunk_size` is open-loop
    within a chunk (LeRobot's default) and smaller values re-plan sooner.
    """
    key = jax.random.key(0) if key is None else key
    frames, states, actions_taken = [], [], []
    for chunk in range(chunks):
        images, state, _ = observe(model, data, renderer)
        key, chunk_key = jax.random.split(key)
        chunk_actions = policy(images, state, chunk_key)
        states.append(state)
        for action in chunk_actions[:execute]:
            apply_action(model, data, action)
            actions_taken.append(action)
            if record:
                frames.append(
                    np.concatenate(render_frames(model, data, renderer), axis=1)
                )

    cube_z = float(cube_pos(model, data)[2])
    return {
        "frames": np.stack(frames) if frames else np.empty(0),
        "states": np.stack(states),
        "actions": np.stack(actions_taken),
        "cube_z": cube_z,
        "success": cube_z > LIFT_SUCCESS_Z,
    }


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    targets: dict[str, np.ndarray],
    q_init_deg: np.ndarray,
    iterations: int = 300,
    damping: float = 1e-3,
    step_size: float = 0.6,
) -> np.ndarray:
    """Damped-least-squares IK on the 5 arm joints for one or more site positions.

    Targeting two sites (`grasp` and `grasp_back`) constrains the approach direction as
    well as the grasp point, which a 5-DoF arm can satisfy approximately. Runs on a scratch
    `MjData` so the caller's simulation state is untouched. Returns joint angles in degrees.
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    adr, dofs = joint_addresses(model), arm_dofs(model)
    lo, hi = joint_limits_deg(model)
    q = np.array(q_init_deg, dtype=float)
    names = list(targets)
    jac = np.zeros((3, model.nv))

    for _ in range(iterations):
        scratch.qpos[adr] = np.deg2rad(q)
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(
            model, scratch
        )  # jacSite reads cdof, which mj_kinematics leaves stale
        error = np.concatenate([targets[n] - scratch.site(n).xpos for n in names])
        if np.linalg.norm(error) < 1e-4:
            break
        rows = []
        for name in names:
            mujoco.mj_jacSite(model, scratch, jac, None, model.site(name).id)
            rows.append(jac[:, dofs].copy())
        jacobian = np.vstack(rows)
        lhs = jacobian @ jacobian.T + damping * np.eye(jacobian.shape[0])
        dq = jacobian.T @ np.linalg.solve(lhs, error)
        q[:5] = np.clip(q[:5] + step_size * np.rad2deg(dq), lo[:5], hi[:5])
    return q


def ik_to_grasp(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    point: np.ndarray,
    q_init_deg: np.ndarray,
    approach: tuple[float, float, float] = (0.35, 0.0, -1.0),
    gripper_deg: float | None = None,
) -> np.ndarray:
    """IK so the jaw opening sits at `point` with the gripper pointing along `approach`."""
    direction = np.array(approach, dtype=float)
    direction /= np.linalg.norm(direction)
    back = np.array(GRASP_LOCAL) - np.array(BACK_LOCAL)
    targets = {
        "grasp": np.asarray(point, dtype=float),
        "grasp_back": np.asarray(point, dtype=float) - np.linalg.norm(back) * direction,
    }
    q = solve_ik(model, data, targets, q_init_deg)
    if gripper_deg is not None:
        q[5] = gripper_deg
    return q


def ik_error(
    model: mujoco.MjModel, data: mujoco.MjData, q_deg: np.ndarray, point: np.ndarray
) -> float:
    """Distance from the jaw-opening centre to `point` at joint configuration `q_deg`."""
    scratch = mujoco.MjData(model)
    scratch.qpos[joint_addresses(model)] = np.deg2rad(q_deg)
    mujoco.mj_kinematics(model, scratch)
    return float(np.linalg.norm(scratch.site("grasp").xpos - np.asarray(point)))
