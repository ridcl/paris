"""Minimal SmolVLA -> SO101 rollout in MuJoCo.

Observe three cameras, ask SmolVLA for 50 future joint positions, execute part of the chunk,
repeat. Writes what the policy saw to `output/so101_smolvla.mp4` and reports whether the
cube ended up off the floor. The scene and the loop live in `paris.sim`, the model wrapper
in `paris.policy`; for a success rate over many placements use `paris.training.evaluate`.

    uv run python src/paris/example.py --task "pick up the red cube"
    uv run python src/paris/example.py --checkpoint output/smolvla_so101.safetensors
"""

from __future__ import annotations

import argparse
import os

os.environ["MUJOCO_GL"] = "egl"  # Makes rendering work in devcontainer

import imageio.v3 as iio  # noqa: E402
import jax  # noqa: E402
import mujoco  # noqa: E402

from paris import sim  # noqa: E402
from paris.policy import Policy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick up the red cube")
    parser.add_argument("--chunks", type=int, default=2, help="policy calls")
    parser.add_argument(
        "--execute", type=int, default=50, help="actions used per chunk"
    )
    parser.add_argument(
        "--checkpoint", help="finetuned weights from paris.training.train"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="output/so101_smolvla.mp4")
    args = parser.parse_args()

    model = sim.build_scene()
    data = mujoco.MjData(model)
    sim.reset(model, data)

    policy = Policy(args.task, checkpoint=args.checkpoint)
    print(f"task: {args.task!r}; {sim.steps_per_action(model)} sim steps per action")

    with mujoco.Renderer(
        model, height=sim.RENDER_SIZE, width=sim.RENDER_SIZE
    ) as renderer:
        episode = sim.rollout(
            model,
            data,
            renderer,
            policy,
            chunks=args.chunks,
            execute=args.execute,
            key=jax.random.key(args.seed),
        )

    print(
        f"cube ended at z = {episode['cube_z'] * 100:.1f} cm"
        f" ({'lifted' if episode['success'] else 'still down'})"
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    iio.imwrite(args.out, episode["frames"], fps=sim.FPS)
    print(f"wrote {args.out} ({len(episode['frames'])} frames of {sim.CAMERAS})")


if __name__ == "__main__" and "__file__" in globals():
    main()
