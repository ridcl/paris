"""Minimal SmolVLA -> SO101 loop in MuJoCo.

Every chunk: render three cameras, ask SmolVLA for 50 future joint positions, execute the
first `--execute` of them as position targets, repeat. Writes a video of what the policy
sees to `output/so101_smolvla.mp4`.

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

os.environ.setdefault("MUJOCO_GL", "egl")

from PIL import Image
import imageio.v3 as iio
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
CAMERAS = ("front", "side", "wrist")  # smolvla_base was trained with three views
FPS = 30  # SO100/SO101 datasets are recorded at 30 Hz: one action per 1/30 s
RENDER_SIZE = 256  # what the datasets store; resize_with_pad takes it to 512
HOME_DEG = (0.0, -40.0, 60.0, 40.0, 0.0, 20.0)


def build_scene(cube_pos=(0.22, 0.0, 0.015)) -> mujoco.MjModel:
    """SO101 + a cube to talk about + three cameras, all added to `scene.xml` in memory."""
    spec = mujoco.MjSpec.from_file(SCENE)

    # an immobile body the fixed cameras can aim at (cameras can target bodies only)
    spec.worldbody.add_body(name="workspace", pos=[0.15, 0.0, 0.08])

    cube = spec.worldbody.add_body(name="cube", pos=list(cube_pos))
    cube.add_freejoint()
    cube.add_geom(
        name="cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.015, 0.015, 0.015],
        rgba=[0.85, 0.15, 0.15, 1.0],
        mass=0.02,
    )

    # `targetbody` cameras keep aiming at a body, which saves us any quaternion algebra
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
    spec.body("gripper").add_camera(
        name="wrist",
        pos=[0.0, -0.08, 0.06],
        fovy=75,
        mode=target,
        targetbody="moving_jaw_so101_v1",
    )
    return spec.compile()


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
        joint-position policy both are the same physical quantity. After finetuning, use
        your own dataset's stats for each.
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
        actions = np.asarray(chunk)[0, :, : len(JOINTS)]
        return actions * self.std + self.mean


def observe(
    model, data, renderer, qpos_adr
) -> tuple[list[jax.Array], np.ndarray, np.ndarray]:
    """Render the cameras into model inputs, and read the joints as LeRobot degrees."""
    images, frames = [], []
    for camera in CAMERAS:
        renderer.update_scene(data, camera=camera)
        rgb = renderer.render()
        frames.append(rgb)
        img = jnp.asarray(rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
        images.append(vla.resize_with_pad(img, 512, 512) * 2.0 - 1.0)
    state_deg = np.rad2deg(data.qpos[qpos_adr])
    return images, state_deg, np.concatenate(frames, axis=1)


def to_pil(arr: jax.Array) -> Image.Image:
    arr = np.array(jnp.transpose(arr, (1, 2, 0)))
    if np.issubdtype(arr.dtype, np.floating):
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick up the red cube")
    parser.add_argument("--chunks", type=int, default=2, help="policy calls")
    parser.add_argument(
        "--execute", type=int, default=25, help="actions used per chunk"
    )
    parser.add_argument("--out", default="output/so101_smolvla.mp4")
    args = parser.parse_args()

    model = build_scene()
    data = mujoco.MjData(model)
    qpos_adr = [model.joint(name).qposadr[0] for name in JOINTS]
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]

    data.qpos[qpos_adr] = np.deg2rad(HOME_DEG)
    data.ctrl[:] = np.deg2rad(HOME_DEG)
    mujoco.mj_forward(model, data)

    policy = Policy(args.task)
    steps_per_action = round((1 / FPS) / model.opt.timestep)
    print(f"task: {args.task!r}; {steps_per_action} sim steps per action")

    frames = []
    with mujoco.Renderer(model, height=RENDER_SIZE, width=RENDER_SIZE) as renderer:
        for chunk in range(args.chunks):
            images, state_deg, _ = observe(model, data, renderer, qpos_adr)
            actions = policy(images, state_deg, jax.random.key(chunk))
            print(
                f"chunk {chunk}: state {state_deg.round(1)} -> action {actions[0].round(1)}"
            )

            for action in actions[: args.execute]:
                # LeRobot SO101 speaks degrees for the joints and 0..100 for the gripper,
                # which is also 0..100 degrees of jaw travel in this MJCF -> one deg2rad.
                data.ctrl[:] = np.clip(np.deg2rad(action), lo, hi)
                for _ in range(steps_per_action):
                    mujoco.mj_step(model, data)
                frames.append(observe(model, data, renderer, qpos_adr)[2])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    iio.imwrite(args.out, np.stack(frames), fps=FPS)
    print(f"wrote {args.out} ({len(frames)} frames of {CAMERAS})")


if __name__ == "__main__" and "__file__" in globals():
    main()
