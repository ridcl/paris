"""Scripted pick-and-lift demonstrations on the SO-101 sim, for flow-matching training.

An IK-driven expert drives the jaw opening onto a randomly placed cube, closes and lifts.
Every control step stores the three camera views, the joint state and the commanded action,
so a recorded episode is exactly what a policy has to reproduce.

    uv run python -m paris.training.collect --episodes 50
    uv run python -m paris.training.collect --episodes 2 --video   # eyeball the expert

Each episode becomes `episode_XXXX.npz` (state/action/meta) plus one mp4 per camera; the
run ends by writing `meta.json` with the fps, camera order and dataset statistics. Only
successful episodes are kept, and `paris.training.dataset` reads the result.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco picks its GL backend

import imageio.v3 as iio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from paris import sim  # noqa: E402

TASK = "pick up the red cube and lift it"
# the jaws bottom out 16.8 mm apart, so a ~25 mm cube is what gets a real pinch
CUBE_SIDE = 0.025
CUBE_X = (0.19, 0.24)
CUBE_Y = (-0.03, 0.03)
LIFT_SUCCESS_Z = sim.LIFT_SUCCESS_Z

# The prongs are ~5 cm long, so the gripper has to come down almost vertically and back off
# along that same axis - standing off vertically drives the fingertips into the cube. This
# direction and the phase timings were picked by sweeping success rate over cube positions.
APPROACH = (0.2, 0.0, -1.0)
STANDOFF = 0.07

# (name, phase kind, frames spent reaching the waypoint)
#
# The episode ends at the lift. Swinging the arm while holding was the original plan, but
# this MJCF's convex-hull jaws let the cube creep out within about a second (measured:
# 10/12 lifts succeed, 1-7/12 survive a further hold or swing), so the demonstrated task is
# reach-grasp-lift. Extending it needs better jaw collision geometry, not a longer script.
PHASES = (
    ("approach", "standoff", 22),
    ("descend", "grasp", 18),
    ("close", "squeeze", 14),
    ("lift", "lift", 25),
    ("settle", "hold", 6),
)


def _gripper_angles() -> tuple[float, float]:
    """Pre-grasp opening (cube plus clearance) and the squeeze target."""
    return sim.gripper_deg_for_gap(CUBE_SIDE * 1000 + 15.0), -5.0


def plan(
    model: mujoco.MjModel, data: mujoco.MjData, cube: np.ndarray
) -> list[np.ndarray] | None:
    """Joint configurations (degrees) for each phase, or None if the cube is unreachable."""
    open_deg, closed_deg = _gripper_angles()
    approach = np.array(APPROACH, dtype=float)
    approach /= np.linalg.norm(approach)
    q = sim.state_deg(model, data)
    plan_q = []
    for _, kind, _ in PHASES:
        if kind == "hold":
            q = q.copy()
        else:
            point = {
                "standoff": cube - STANDOFF * approach,
                "grasp": cube,
                "squeeze": cube,
                "lift": cube + np.array([0.0, 0.0, 0.12]),
            }[kind]
            grip = open_deg if kind in ("standoff", "grasp") else closed_deg
            q = sim.ik_to_grasp(
                model, data, point, q, approach=tuple(approach), gripper_deg=grip
            )
            if sim.ik_error(model, data, q, point) > 5e-3:
                return None
        q[5] = open_deg if kind in ("standoff", "grasp") else closed_deg
        plan_q.append(q)
    return plan_q


def run_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    cube_xy: tuple[float, float],
) -> dict | None:
    """Execute the scripted plan, recording (state, action, frames) at every control step."""
    sim.reset(model, data)
    sim.place_cube(model, data, cube_xy, CUBE_SIDE)

    cube = sim.cube_pos(model, data)
    plan_q = plan(model, data, cube)
    if plan_q is None:
        return None

    states, actions, frames = [], [], []
    q_current = sim.state_deg(model, data)
    for (_, _, steps), q_target in zip(PHASES, plan_q, strict=True):
        for step in range(steps):
            action = q_current + (q_target - q_current) * (step + 1) / steps
            state, frame = sim.state_deg(model, data), sim.render_frames(
                model, data, renderer
            )
            states.append(state)
            actions.append(action)
            frames.append(frame)
            sim.apply_action(model, data, action)
        q_current = q_target

    lifted = float(sim.cube_pos(model, data)[2])
    return {
        "state": np.asarray(states, dtype=np.float32),
        "action": np.asarray(actions, dtype=np.float32),
        "frames": np.asarray(frames, dtype=np.uint8),  # [T, n_cam, H, W, 3]
        "cube_xy": np.asarray(cube_xy, dtype=np.float32),
        "cube_z_end": lifted,
        "success": lifted > LIFT_SUCCESS_Z,
    }


def save_episode(out_dir: str, index: int, episode: dict) -> None:
    stem = os.path.join(out_dir, f"episode_{index:04d}")
    np.savez(
        f"{stem}.npz",
        state=episode["state"],
        action=episode["action"],
        cube_xy=episode["cube_xy"],
        cube_z_end=np.float32(episode["cube_z_end"]),
    )
    for camera_index, camera in enumerate(sim.CAMERAS):
        iio.imwrite(
            f"{stem}_{camera}.mp4",
            episode["frames"][:, camera_index],
            fps=sim.FPS,
            codec="libx264",
        )


# A joint the expert never moves (wrist_roll, here) has zero variance, and dividing by it
# would blow up the normalized state as soon as the real robot deviates slightly. Floor the
# spread at half a degree.
STD_FLOOR_DEG = 0.5


def write_meta(out_dir: str) -> dict:
    """Dataset statistics over every episode in `out_dir`, read back from disk.

    Reading from disk (rather than from the episodes this process happened to collect)
    keeps the statistics correct when a run appends to an existing dataset, or when several
    sharded collectors write into the same directory.
    """
    states, actions = [], []
    for path in sorted(glob.glob(os.path.join(out_dir, "episode_*.npz"))):
        with np.load(path) as blob:
            states.append(blob["state"])
            actions.append(blob["action"])
    if not states:
        raise SystemExit(f"no episodes in {out_dir}")
    episode_count = len(states)
    states = np.concatenate(states)
    actions = np.concatenate(actions)
    meta = {
        "task": TASK,
        "fps": sim.FPS,
        "cameras": list(sim.CAMERAS),
        "joints": list(sim.JOINTS),
        "render_size": sim.RENDER_SIZE,
        "cube_side": CUBE_SIDE,
        "episodes": episode_count,
        "frames": int(len(states)),
        "state_mean": states.mean(0).tolist(),
        "state_std": np.maximum(states.std(0), STD_FLOOR_DEG).tolist(),
        "action_mean": actions.mean(0).tolist(),
        "action_std": np.maximum(actions.std(0), STD_FLOOR_DEG).tolist(),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes", type=int, default=50, help="successful episodes to add"
    )
    parser.add_argument("--out", default="data/so101_pick")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--start-index",
        type=int,
        default=-1,
        help="first episode number to write (default: after the existing ones). Give"
        " disjoint ranges to run several collectors into one directory.",
    )
    parser.add_argument(
        "--meta-only",
        action="store_true",
        help="just recompute meta.json from the episodes on disk",
    )
    parser.add_argument(
        "--attempts", type=int, default=0, help="cap on attempts (0 = 3x episodes)"
    )
    parser.add_argument(
        "--video", action="store_true", help="also write a tiled preview mp4"
    )
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.meta_only:
        meta = write_meta(args.out)
        print(f"meta.json: {meta['episodes']} episodes, {meta['frames']} frames")
        return

    existing = len(glob.glob(os.path.join(args.out, "episode_*.npz")))
    start = existing if args.start_index < 0 else args.start_index
    print(f"{existing} episodes already in {args.out}; writing from index {start}")
    rng = np.random.default_rng(args.seed)
    model = sim.build_scene(cube_side=CUBE_SIDE)
    data = mujoco.MjData(model)

    kept: list[dict] = []
    attempts = args.attempts or args.episodes * 3
    with mujoco.Renderer(
        model, height=sim.RENDER_SIZE, width=sim.RENDER_SIZE
    ) as renderer:
        for attempt in range(attempts):
            if len(kept) >= args.episodes:
                break
            cube_xy = (rng.uniform(*CUBE_X), rng.uniform(*CUBE_Y))
            episode = run_episode(model, data, renderer, cube_xy)
            if episode is None:
                print(f"attempt {attempt:3d}: cube {np.round(cube_xy, 3)} unreachable")
                continue
            status = "kept" if episode["success"] else "failed"
            print(
                f"attempt {attempt:3d}: cube {np.round(cube_xy, 3)} -> cube z"
                f" {episode['cube_z_end'] * 100:5.1f} cm  {status}"
            )
            if not episode["success"]:
                continue
            save_episode(args.out, start + len(kept), episode)
            if args.video and len(kept) == 0:
                tiled = np.concatenate(
                    list(episode["frames"].transpose(1, 0, 2, 3, 4)), axis=2
                )
                iio.imwrite(
                    "output/demo_preview.mp4", tiled, fps=sim.FPS, codec="libx264"
                )
            kept.append(episode)

    if not kept:
        raise SystemExit("no successful episodes: check the expert before collecting")
    meta = write_meta(args.out)
    print(
        f"\nadded {len(kept)} episodes; {meta['episodes']} total"
        f" ({meta['frames']} frames) in {args.out}\n"
        f"action mean {np.round(meta['action_mean'], 1)}\naction std  {np.round(meta['action_std'], 1)}"
    )


if __name__ == "__main__":
    main()
