"""Minimal SmolVLA -> SO101 loop in MuJoCo.

Every chunk: render three cameras, ask SmolVLA for 50 future joint positions, execute the
first `--execute` of them as position targets, repeat. Writes a video of what the policy
sees to `output/so101_smolvla.mp4`. The scene, cameras and control conventions come from
`paris.sim`, so this shares them with the demo collector.

    uv run python src/paris/example.py --task "pick up the red cube"

This is the plumbing, not a working manipulator. `lerobot/smolvla_base` is a *base*
checkpoint meant to be finetuned: it has never seen this scene or these camera poses, and
it ships only action statistics from its SO100 pretraining mix (no state statistics at
all). In practice it emits small smooth motions around the current pose and does not go
for the cube. What is real here is the loop: observation layout, tokenization,
normalization, action decoding, and the control cadence.
"""

from __future__ import annotations

import argparse
import os
os.environ["MUJOCO_GL"] = "egl"  # Makes rendering work in devcontainer

import imageio.v3 as iio
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from PIL import Image

from paris import sim, vla


class Policy:
    """SmolVLA behind a `(images, state_deg) -> [chunk, 6] degrees` interface."""

    VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # supplies the tokenizer

    def __init__(self, task: str, repo_id: str = "lerobot/smolvla_base"):
        from transformers import AutoTokenizer

        self.model = vla.load_smolvla(repo_id)
        self.cfg = self.model.cfg
        self.mean, self.std = self._load_stats(repo_id)

        # the reference pipeline appends a newline to the task before tokenizing
        tokenizer = AutoTokenizer.from_pretrained(self.VLM)
        tokens = tokenizer(
            task if task.endswith("\n") else task + "\n",
            padding="max_length",
            padding_side="right",
            max_length=self.cfg.tokenizer_max_length,
            truncation=True,
            return_tensors="np",
        )
        self.tokens = jnp.asarray(tokens["input_ids"].astype(np.int32))
        self.token_masks = jnp.asarray(tokens["attention_mask"].astype(bool))

    @staticmethod
    def _load_stats(repo_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Action mean/std from the checkpoint's normalizer step.

        `smolvla_base` carries three buffers (`so100`, `so100-red`, `so100-blue`) and no
        state statistics at all, so we reuse the action statistics for the state: for a
        joint-position policy both are the same physical quantity. After finetuning on the
        scripted demos, use `meta.json` from the collected dataset instead.
        """
        from safetensors.numpy import load_file

        path = vla._fetch(
            repo_id, "policy_preprocessor_step_5_normalizer_processor.safetensors"
        )
        stats = load_file(path)
        return stats["so100.buffer.action.mean"], stats["so100.buffer.action.std"]

    def __call__(
        self, images: list[jax.Array], state_deg: np.ndarray, key
    ) -> np.ndarray:
        state = (state_deg - self.mean) / (self.std + 1e-8)
        state = vla.pad_vector(
            jnp.asarray(state[None], jnp.float32), self.cfg.max_state_dim
        )
        chunk = self.model.sample_actions(
            images,
            [jnp.ones((1,), bool)] * len(images),
            self.tokens,
            self.token_masks,
            state,
            key=key,
        )
        actions = np.asarray(chunk)[0, :, : len(sim.JOINTS)]
        return actions * self.std + self.mean


def to_pil(arr: jax.Array) -> Image.Image:
    out = np.array(jnp.transpose(arr, (1, 2, 0)))
    if np.issubdtype(out.dtype, np.floating):
        out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick up the red cube")
    parser.add_argument("--chunks", type=int, default=2, help="policy calls")
    parser.add_argument(
        "--execute", type=int, default=25, help="actions used per chunk"
    )
    parser.add_argument("--out", default="output/so101_smolvla.mp4")
    args = parser.parse_args()

    model = sim.build_scene()
    data = mujoco.MjData(model)
    sim.reset(model, data)

    policy = Policy(args.task)
    print(f"task: {args.task!r}; {sim.steps_per_action(model)} sim steps per action")

    frames = []
    with mujoco.Renderer(
        model, height=sim.RENDER_SIZE, width=sim.RENDER_SIZE
    ) as renderer:
        for chunk in range(args.chunks):
            images, state_deg, _ = sim.observe(model, data, renderer)
            actions = policy(images, state_deg, jax.random.key(chunk))
            print(
                f"chunk {chunk}: state {state_deg.round(1)} -> action {actions[0].round(1)}"
            )
            for action in actions[: args.execute]:
                sim.apply_action(model, data, action)
                frames.append(
                    np.concatenate(sim.render_frames(model, data, renderer), axis=1)
                )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    iio.imwrite(args.out, np.stack(frames), fps=sim.FPS)
    print(f"wrote {args.out} ({len(frames)} frames of {sim.CAMERAS})")


if __name__ == "__main__" and "__file__" in globals():
    main()
