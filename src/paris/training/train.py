"""Finetune SmolVLA on a directory of scripted demos with flow matching.

    uv run python -m paris.training.train --data data/so101_pick --steps 2000

Flow matching in three lines (`SmolVLA.losses` does them internally):

    x_t = t * noise + (1 - t) * action_chunk      # straight path from data to noise
    u_t = noise - action_chunk                    # the velocity that path travels at
    loss = || v_theta(x_t, t, observation) - u_t || ^ 2

At inference `sample_actions` integrates `v_theta` backwards from t=1 to t=0, so training
is just teaching the network that velocity field. Timesteps come from Beta(1.5, 1) scaled
to (0.001, 1.0], the openpi/SmolVLA choice that concentrates samples near t=1 where the
integration starts.

Only the action expert and the projections are trained (~100M of 403M parameters); the VLM
stays frozen, which is SmolVLA's own finetuning recipe and keeps the vision tower's
activations out of the backward pass.

The checkpoint holds just those trained tensors, so inference reloads the base and applies
them on top:

    model = vla.load_smolvla()
    train.load_checkpoint(model, "output/smolvla_so101.safetensors")
"""

from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from paris import vla
from paris.training import dataset as dataset_lib

# everything that is not part of the frozen VLM: expert layers, state/action projections
TRAINABLE = nnx.All(nnx.Param, nnx.Not(nnx.PathContains("vlm")))

TASK_TOKENIZER = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def tokenize(task: str, max_length: int) -> tuple[jax.Array, jax.Array]:
    """Tokenize the (single) task string; the reference pipeline appends a newline first."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TASK_TOKENIZER)
    out = tokenizer(
        task if task.endswith("\n") else task + "\n",
        padding="max_length",
        padding_side="right",
        max_length=max_length,
        truncation=True,
        return_tensors="np",
    )
    return (
        jnp.asarray(out["input_ids"].astype(np.int32)),
        jnp.asarray(out["attention_mask"].astype(bool)),
    )


def to_images(frames: np.ndarray) -> list[jax.Array]:
    """[B, n_cam, H, W, 3] uint8 -> one [B, 3, 512, 512] array per camera, in [-1, 1]."""
    raw = frames.astype(np.float32) / 255.0
    images = []
    for camera in range(frames.shape[1]):
        chw = jnp.asarray(raw[:, camera].transpose(0, 3, 1, 2))
        images.append(vla.resize_with_pad(chw, 512, 512) * 2.0 - 1.0)
    return images


def flow_matching_loss(
    model: vla.SmolVLA,
    images: list[jax.Array],
    img_masks: list[jax.Array],
    tokens: jax.Array,
    token_masks: jax.Array,
    state: jax.Array,
    actions: jax.Array,
    action_is_pad: jax.Array,
    noise: jax.Array,
    time_t: jax.Array,
    action_dim: int,
) -> jax.Array:
    """Mean squared velocity error over the real action dims and the unpadded timesteps."""
    losses = model.losses(
        images, img_masks, tokens, token_masks, state, actions, noise, time_t
    )
    # drop the zeros SmolVLA pads actions out to 32 with, and the steps past the
    # end of the episode, so neither is trained on
    losses = losses[:, :, :action_dim]
    keep = ~action_is_pad[:, :, None]
    return jnp.sum(losses * keep) / jnp.maximum(jnp.sum(keep) * action_dim, 1)


def make_batch(
    demos: dataset_lib.Demos,
    rng: np.random.Generator,
    batch_size: int,
    cfg: vla.SmolVLAConfig,
) -> dict:
    """One training batch, already in the model's input layout."""
    batch = demos.batch(rng, batch_size=batch_size, chunk_size=cfg.chunk_size)
    return {
        "images": to_images(batch["frames"]),
        "state": vla.pad_vector(jnp.asarray(batch["state"]), cfg.max_state_dim),
        "actions": vla.pad_vector(jnp.asarray(batch["action"]), cfg.max_action_dim),
        "action_is_pad": jnp.asarray(batch["action_is_pad"]),
    }


def save_checkpoint(model: vla.SmolVLA, path: str, info: dict) -> None:
    """Save the trained (unfrozen) parameters, keyed by their nnx path."""
    from safetensors.flax import save_file

    state = nnx.state(model, TRAINABLE).flat_state()
    save_file({".".join(map(str, p)): v[...] for p, v in state}, path)
    with open(f"{os.path.splitext(path)[0]}.json", "w") as handle:
        json.dump(info, handle, indent=2)


def load_checkpoint(model: vla.SmolVLA, path: str) -> None:
    """Load a checkpoint written by `save_checkpoint` into a freshly loaded base model."""
    from safetensors.flax import load_file

    tensors = load_file(path)
    flat = nnx.state(model, TRAINABLE).flat_state()
    values = [nnx.Param(tensors[".".join(map(str, p))]) for p, _ in flat]
    filled = nnx.statelib.FlatState.from_sorted_keys_values(flat.paths, values)
    nnx.update(model, filled.to_nested_state())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/so101_pick")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="output/smolvla_so101.safetensors")
    parser.add_argument("--repo-id", default="lerobot/smolvla_base")
    args = parser.parse_args()

    demos = dataset_lib.Demos(args.data)
    print(f"{len(demos)} episodes, {demos.meta['frames']} frames, task {demos.task!r}")

    model = vla.load_smolvla(args.repo_id)
    cfg = model.cfg
    action_dim = len(demos.meta["joints"])
    tokens, token_masks = tokenize(demos.task, cfg.tokenizer_max_length)
    tokens = jnp.repeat(tokens, args.batch_size, axis=0)
    token_masks = jnp.repeat(token_masks, args.batch_size, axis=0)
    img_masks = [jnp.ones((args.batch_size,), bool)] * len(demos.cameras)

    trainable = nnx.state(model, TRAINABLE)
    print(
        f"training {sum(x.size for _, x in trainable.flat_state()) / 1e6:.1f}M parameters"
        f" of {sum(x.size for _, x in nnx.state(model, nnx.Param).flat_state()) / 1e6:.1f}M"
    )

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.lr,
        warmup_steps=args.warmup,
        decay_steps=max(args.steps, args.warmup + 1),
        end_value=args.lr * 0.02,
    )
    optimizer = nnx.Optimizer(
        model,
        optax.chain(
            optax.clip_by_global_norm(10.0),
            optax.adamw(schedule, b1=0.9, b2=0.95, weight_decay=1e-10),
        ),
        wrt=TRAINABLE,
    )

    # `img_masks`, `tokens`, `token_masks` and `action_dim` are the same every step (one
    # task, fixed batch size), so the step closes over them instead of re-passing them.
    @nnx.jit
    def train_step(model, optimizer, images, state, actions, action_is_pad, key):
        noise_key, time_key = jax.random.split(key)
        noise = jax.random.normal(noise_key, actions.shape, dtype=jnp.float32)
        # Beta(1.5, 1) * 0.999 + 0.001: more weight near t=1, where sampling starts
        time_t = (
            jax.random.beta(time_key, 1.5, 1.0, (actions.shape[0],)) * 0.999 + 0.001
        )

        loss, grads = nnx.value_and_grad(
            flow_matching_loss, argnums=nnx.DiffState(0, TRAINABLE)
        )(
            model,
            images,
            img_masks,
            tokens,
            token_masks,
            state,
            actions,
            action_is_pad,
            noise,
            time_t,
            action_dim,
        )
        optimizer.update(model, grads)
        return loss

    rng = np.random.default_rng(args.seed)
    key = jax.random.key(args.seed)
    recent: list[float] = []
    started = time.time()
    for step in range(1, args.steps + 1):
        batch = make_batch(demos, rng, args.batch_size, cfg)
        key, step_key = jax.random.split(key)
        loss = float(
            train_step(
                model,
                optimizer,
                batch["images"],
                batch["state"],
                batch["actions"],
                batch["action_is_pad"],
                step_key,
            )
        )
        recent.append(loss)
        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - started
            print(
                f"step {step:5d}/{args.steps}  loss {np.mean(recent[-args.log_every:]):.4f}"
                f"  lr {float(schedule(step)):.2e}  {elapsed / step:.2f} s/step"
            )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_checkpoint(
        model,
        args.out,
        {
            "steps": args.steps,
            "final_loss": float(np.mean(recent[-args.log_every :])),
            "data": args.data,
            "task": demos.task,
            "state_mean": demos.state_mean.tolist(),
            "state_std": demos.state_std.tolist(),
            "action_mean": demos.action_mean.tolist(),
            "action_std": demos.action_std.tolist(),
        },
    )
    print(f"wrote {args.out} (+ .json with the normalization stats)")


if __name__ == "__main__" and "__file__" in globals():
    main()
