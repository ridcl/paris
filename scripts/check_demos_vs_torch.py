"""Check that a recorded demo batch feeds SmolVLA identically in JAX and in LeRobot's torch.

`scripts/port_smolvla.py` compares the two implementations on random tensors. This one
compares them on real data from `paris.training.collect`, so it also covers the dataset
contract: frame -> image tensor, degrees -> normalized state/action, chunk padding, and the
masked flow-matching loss.

    uv run --group ref python scripts/check_demos_vs_torch.py --data data/so101_pick
"""

import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/so101_pick")
parser.add_argument("--batch", type=int, default=2)
parser.add_argument("--chunk-size", type=int, default=50)
parser.add_argument("--repo-id", default="lerobot/smolvla_base")
args = parser.parse_args()

os.environ["JAX_PLATFORMS"] = "cpu"  # keep both frameworks on the same float32 math
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from paris import vla  # noqa: E402
from paris.training import dataset as dataset_lib  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
torch.backends.cuda.matmul.allow_tf32 = False

TOLERANCES = {"image tensors": 1e-5, "flow-matching losses": 1e-3, "masked loss": 1e-4}


def main() -> int:
    from lerobot.policies.common.vla_utils import resize_with_pad
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    demos = dataset_lib.Demos(args.data)
    print(f"{len(demos)} episodes, task {demos.task!r}, cameras {demos.cameras}")

    rng = np.random.default_rng(0)
    batch = demos.batch(rng, batch_size=args.batch, chunk_size=args.chunk_size)
    frames = batch["frames"]  # [B, n_cam, H, W, 3] uint8
    print(
        f"batch: frames {frames.shape}, action {batch['action'].shape}, "
        f"padded steps {int(batch['action_is_pad'].sum())}"
    )

    print("\nloading torch reference ...")
    policy = SmolVLAPolicy.from_pretrained(args.repo_id).to("cpu").float().eval()
    ref, cfg = policy.model, policy.config
    model = vla.load_smolvla(args.repo_id)

    # ---------------------------------------------------------------- images
    raw = frames.astype(np.float32) / 255.0  # [B, n_cam, H, W, 3] in [0, 1]
    jax_images, torch_images = [], []
    diffs = {}
    for camera in range(frames.shape[1]):
        chw = np.ascontiguousarray(raw[:, camera].transpose(0, 3, 1, 2))  # [B, 3, H, W]
        theirs = (
            resize_with_pad(torch.from_numpy(chw), 512, 512, pad_value=0) * 2.0 - 1.0
        )
        ours = vla.resize_with_pad(jnp.asarray(chw), 512, 512) * 2.0 - 1.0
        torch_images.append(theirs)
        jax_images.append(ours)
        diffs[camera] = float(np.abs(theirs.numpy() - np.asarray(ours)).max())
    print(
        f"\nimage tensors: max|Δ| = {max(diffs.values()):.3e} over {len(diffs)} cameras"
    )

    # ------------------------------------------------------ state / actions
    state = vla.pad_vector(jnp.asarray(batch["state"], jnp.float32), cfg.max_state_dim)
    actions = vla.pad_vector(
        jnp.asarray(batch["action"], jnp.float32), cfg.max_action_dim
    )
    noise = jnp.asarray(rng.normal(size=actions.shape).astype(np.float32))
    time = jnp.asarray(np.linspace(0.2, 0.8, args.batch).astype(np.float32))

    tokenizer = ref.vlm_with_expert.processor.tokenizer
    tokenized = tokenizer(
        [demos.task + "\n"] * args.batch,
        padding="max_length",
        padding_side="right",
        max_length=cfg.tokenizer_max_length,
        truncation=True,
        return_tensors="np",
    )
    tokens = tokenized["input_ids"].astype(np.int32)
    token_masks = tokenized["attention_mask"].astype(bool)
    masks = [np.ones((args.batch,), dtype=bool)] * frames.shape[1]

    # ------------------------------------------------------------- losses
    with torch.no_grad():
        torch_losses = ref.forward(
            torch_images,
            [torch.from_numpy(m) for m in masks],
            torch.from_numpy(tokens).long(),
            torch.from_numpy(token_masks),
            torch.from_numpy(np.asarray(state)),
            torch.from_numpy(np.asarray(actions)),
            torch.from_numpy(np.asarray(noise)),
            torch.from_numpy(np.asarray(time)),
        ).numpy()
    jax_losses = np.asarray(
        model.losses(
            jax_images,
            [jnp.asarray(m) for m in masks],
            jnp.asarray(tokens),
            jnp.asarray(token_masks),
            state,
            actions,
            noise,
            time,
        )
    )
    results = {
        "image tensors": max(diffs.values()),
        "flow-matching losses": float(np.abs(torch_losses - jax_losses).max()),
    }

    # the reduction a trainer uses: real action dims only, padded timesteps masked out
    keep = (~batch["action_is_pad"])[:, :, None]
    action_dim = len(demos.meta["joints"])
    denom = max(int(keep.sum()) * action_dim, 1)
    masked_theirs = float((torch_losses[:, :, :action_dim] * keep).sum() / denom)
    masked_ours = float((jax_losses[:, :, :action_dim] * keep).sum() / denom)
    results["masked loss"] = abs(masked_theirs - masked_ours)

    print(f"\n{'stage':<24} {'max|Δ|':>12} {'tolerance':>12} {'status':>8}")
    failed = 0
    for name, diff in results.items():
        ok = diff <= TOLERANCES[name]
        failed += not ok
        print(
            f"{name:<24} {diff:>12.3e} {TOLERANCES[name]:>12.3e} {'ok' if ok else 'FAIL':>8}"
        )
    print(f"\nmasked loss: torch {masked_theirs:.6f} vs jax {masked_ours:.6f}")
    print(
        "dataset feeds both implementations identically" if not failed else "MISMATCH"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
