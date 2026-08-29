"""Measure how often a policy actually picks the cube, over randomized placements.

    uv run python -m paris.training.evaluate --checkpoint output/smolvla_so101.safetensors
    uv run python -m paris.training.evaluate --episodes 20 --execute 25   # re-plan sooner

Each episode resets the arm to `HOME_DEG`, drops the cube somewhere in the same range the
demos used, and runs the closed-loop rollout. Success is the cube's centre ending above
`sim.LIFT_SUCCESS_Z`, the same criterion `paris.training.collect` filters demos with, so the
number is directly comparable to the scripted expert's rate.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v3 as iio  # noqa: E402
import jax  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from paris import sim  # noqa: E402
from paris.policy import Policy  # noqa: E402
from paris.training import collect  # noqa: E402


def evaluate(
    policy,
    episodes: int,
    *,
    chunks: int,
    execute: int,
    seed: int = 0,
    video_path: str | None = None,
) -> dict:
    """Run `episodes` rollouts from random cube placements and summarize the outcomes."""
    model = sim.build_scene(cube_side=collect.CUBE_SIDE)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)

    results = []
    with mujoco.Renderer(
        model, height=sim.RENDER_SIZE, width=sim.RENDER_SIZE
    ) as renderer:
        for episode in range(episodes):
            cube_xy = (rng.uniform(*collect.CUBE_X), rng.uniform(*collect.CUBE_Y))
            sim.reset(model, data)
            sim.place_cube(model, data, cube_xy, collect.CUBE_SIDE)

            out = sim.rollout(
                model,
                data,
                renderer,
                policy,
                chunks=chunks,
                execute=execute,
                key=jax.random.key(seed + episode),
                record=video_path is not None and episode == 0,
            )
            results.append({"cube_xy": cube_xy, **out})
            print(
                f"episode {episode:3d}: cube {np.round(cube_xy, 3)} -> z"
                f" {out['cube_z'] * 100:5.1f} cm  {'lifted' if out['success'] else '-'}"
            )
            if video_path is not None and episode == 0:
                os.makedirs(os.path.dirname(video_path), exist_ok=True)
                iio.imwrite(video_path, out["frames"], fps=sim.FPS)

    lifted = [r["success"] for r in results]
    heights = np.array([r["cube_z"] for r in results])
    return {
        "episodes": len(results),
        "successes": int(np.sum(lifted)),
        "success_rate": float(np.mean(lifted)),
        "mean_cube_z": float(heights.mean()),
        "max_cube_z": float(heights.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", help="finetuned weights; omit to evaluate the base model"
    )
    parser.add_argument("--task", default=collect.TASK)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument(
        "--chunks", type=int, default=2, help="policy calls per episode"
    )
    parser.add_argument(
        "--execute", type=int, default=50, help="actions used per chunk"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--video", default="output/eval_episode0.mp4", help="empty to skip"
    )
    args = parser.parse_args()

    policy = Policy(args.task, checkpoint=args.checkpoint)
    summary = evaluate(
        policy,
        args.episodes,
        chunks=args.chunks,
        execute=args.execute,
        seed=args.seed,
        video_path=args.video or None,
    )
    print(
        f"\n{summary['successes']}/{summary['episodes']} lifted"
        f" ({summary['success_rate'] * 100:.0f}%)"
        f" | mean final cube z {summary['mean_cube_z'] * 100:.1f} cm"
        f" (best {summary['max_cube_z'] * 100:.1f})"
        f"\ncheckpoint {args.checkpoint or '(base model)'},"
        f" {args.chunks} chunks x {args.execute} actions"
    )


if __name__ == "__main__":
    main()
