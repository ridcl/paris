"""Consistency check: the JAX/NNX SmolVLA port vs LeRobot's torch implementation.

Both sides load `lerobot/smolvla_base` and run in float32 on identical inputs, stage by
stage (vision tower -> prefix/suffix embeddings -> kv cache -> one denoise step -> full
10-step action chunk -> training loss).

    uv run --group ref python scripts/port_smolvla.py            # cpu, batch 2
    uv run --group ref python scripts/port_smolvla.py --device gpu
"""

import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
parser.add_argument("--batch", type=int, default=2)
parser.add_argument("--repo-id", default="lerobot/smolvla_base")
args = parser.parse_args()

# must happen before importing jax
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
if args.device == "cpu":
    os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from paris import vla  # noqa: E402

# keep both frameworks on strict float32 math (no TF32 / bf16 shortcuts)
jax.config.update("jax_default_matmul_precision", "highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

TOLERANCES = {  # max abs diff we accept per stage
    "resize_with_pad": 1e-5,
    "vision + connector": 2e-3,
    "prefix embeddings": 5e-2,  # scaled by sqrt(960), so ~1e-4 relative
    "suffix embeddings": 1e-3,
    "kv cache (keys, layer 0)": 1e-3,
    "kv cache (values, layer 15)": 1e-3,
    "denoise_step v_t": 1e-3,
    "sample_actions (10 steps)": 1e-3,
    "training losses": 1e-3,
}

results: list[tuple[str, float, float]] = []


def report(name: str, torch_out: torch.Tensor, jax_out: jax.Array) -> None:
    a = torch_out.detach().float().cpu().numpy()
    b = np.asarray(jax_out, dtype=np.float32)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    abs_diff = float(np.abs(a - b).max())
    scale = float(np.abs(a).max()) or 1.0
    results.append((name, abs_diff, abs_diff / scale))
    print(f"  {name:<30} max|Δ| = {abs_diff:.3e}   (scale {scale:.3e})")


def main() -> int:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    device = torch.device("cuda" if args.device == "gpu" else "cpu")

    print(f"loading torch reference from {args.repo_id} ...")
    policy = SmolVLAPolicy.from_pretrained(args.repo_id)
    policy = policy.to(device).float().eval()
    ref = policy.model
    cfg_ref = policy.config

    print("loading jax port ...")
    model = vla.load_smolvla(args.repo_id)
    cfg = model.cfg
    assert (cfg.chunk_size, cfg.max_action_dim) == (
        cfg_ref.chunk_size,
        cfg_ref.max_action_dim,
    )
    assert cfg.num_layers == cfg_ref.num_vlm_layers

    # ---------------------------------------------------------------- inputs
    rng = np.random.default_rng(0)
    b = args.batch
    n_cameras = len(cfg_ref.image_features)
    images_np = [
        rng.uniform(-1.0, 1.0, (b, 3, cfg.image_size, cfg.image_size)).astype(
            np.float32
        )
        for _ in range(n_cameras)
    ]
    masks_np = [np.ones((b,), dtype=bool) for _ in range(n_cameras)]

    tokenizer = ref.vlm_with_expert.processor.tokenizer
    tokenized = tokenizer(
        ["pick up the red cube and put it in the bowl"] * b,
        padding="max_length",
        max_length=cfg.tokenizer_max_length,
        truncation=True,
        return_tensors="np",
    )
    tokens_np = tokenized["input_ids"].astype(np.int32)
    token_masks_np = tokenized["attention_mask"].astype(bool)

    state_np = np.zeros((b, cfg.max_state_dim), dtype=np.float32)
    state_np[:, : cfg.state_dim] = rng.normal(size=(b, cfg.state_dim))
    noise_np = rng.normal(size=(b, cfg.chunk_size, cfg.max_action_dim)).astype(
        np.float32
    )
    actions_np = np.zeros((b, cfg.chunk_size, cfg.max_action_dim), dtype=np.float32)
    actions_np[:, :, : cfg.action_dim] = (
        rng.normal(size=(b, cfg.chunk_size, cfg.action_dim)) * 0.3
    )
    time_np = np.linspace(0.2, 0.8, b).astype(np.float32)

    def to_torch(x):
        return torch.from_numpy(np.asarray(x)).to(device)

    t_images = [to_torch(i) for i in images_np]
    t_masks = [to_torch(m) for m in masks_np]
    t_tokens = to_torch(tokens_np).long()
    t_token_masks = to_torch(token_masks_np)
    t_state, t_noise = to_torch(state_np), to_torch(noise_np)
    t_actions, t_time = to_torch(actions_np), to_torch(time_np)

    j_images = [jnp.asarray(i) for i in images_np]
    j_masks = [jnp.asarray(m) for m in masks_np]
    j_tokens, j_token_masks = jnp.asarray(tokens_np), jnp.asarray(token_masks_np)
    j_state, j_noise = jnp.asarray(state_np), jnp.asarray(noise_np)
    j_actions, j_time = jnp.asarray(actions_np), jnp.asarray(time_np)

    print(
        f"\ninputs: batch={b}, cameras={n_cameras}, prefix={n_cameras * cfg.tokens_per_image + cfg.tokenizer_max_length + 1} tokens"
    )
    print("comparing stages (torch float32 vs jax float32):")

    with torch.no_grad():
        # --------------------------------------------- image preprocessing
        from lerobot.policies.common.vla_utils import resize_with_pad

        raw = rng.uniform(0.0, 1.0, (b, 3, 480, 640)).astype(
            np.float32
        )  # a camera-shaped frame
        report(
            "resize_with_pad",
            resize_with_pad(to_torch(raw), *cfg.resize_to, pad_value=0) * 2.0 - 1.0,
            vla.resize_with_pad(jnp.asarray(raw), *cfg.resize_to) * 2.0 - 1.0,
        )

        # ------------------------------------------------------ vision tower
        report(
            "vision + connector",
            ref.vlm_with_expert.embed_image(t_images[0]),
            model.vlm.vision(j_images[0]),
        )

        # ------------------------------------------------- prefix embeddings
        t_prefix, t_prefix_pad, t_prefix_att = ref.embed_prefix(
            t_images, t_masks, t_tokens, t_token_masks, state=t_state
        )
        j_prefix, j_prefix_pad, j_prefix_att = model.embed_prefix(
            j_images, j_masks, j_tokens, j_token_masks, j_state
        )
        report("prefix embeddings", t_prefix, j_prefix)
        assert np.array_equal(t_prefix_pad.cpu().numpy(), np.asarray(j_prefix_pad))
        assert np.array_equal(
            t_prefix_att.cpu().numpy().astype(bool),
            np.asarray(j_prefix_att).astype(bool),
        )

        # ------------------------------------------------- suffix embeddings
        x_t = t_time[:, None, None] * t_noise + (1 - t_time[:, None, None]) * t_actions
        t_suffix, _, _ = ref.embed_suffix(x_t, t_time)
        j_x_t = (
            j_time[:, None, None] * j_noise + (1 - j_time[:, None, None]) * j_actions
        )
        j_suffix, _, _ = model.embed_suffix(j_x_t, j_time)
        report("suffix embeddings", t_suffix, j_suffix)

        # -------------------------------------------------------- prefix kv
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        t_prefix_mask = make_att_2d_masks(t_prefix_pad, t_prefix_att)
        t_prefix_pos = torch.cumsum(t_prefix_pad, dim=1) - 1
        _, past_key_values = ref.vlm_with_expert.forward(
            attention_mask=t_prefix_mask,
            position_ids=t_prefix_pos,
            past_key_values=None,
            inputs_embeds=[t_prefix, None],
            use_cache=True,
        )
        j_prefix_mask = vla.make_att_2d_masks(j_prefix_pad, j_prefix_att)
        j_prefix_pos = jnp.cumsum(j_prefix_pad, axis=1) - 1
        cache = model.prefill(j_prefix, j_prefix_mask, j_prefix_pos)
        report(
            "kv cache (keys, layer 0)",
            past_key_values.layers[0].keys.transpose(1, 2),
            cache[0][0],
        )
        report(
            "kv cache (values, layer 15)",
            past_key_values.layers[cfg.num_layers - 1].values.transpose(1, 2),
            cache[cfg.num_layers - 1][1],
        )

        # ------------------------------------------------------ denoise step
        t_v = ref.denoise_step(t_prefix_pad, past_key_values, x_t, t_time)
        past_key_values.crop(t_prefix_pad.shape[1])
        j_v = model.denoise_step(cache, j_prefix_pad, j_x_t, j_time)
        report("denoise_step v_t", t_v, j_v)

        # ---------------------------------------------------- action chunk
        t_actions_out = ref.sample_actions(
            t_images, t_masks, t_tokens, t_token_masks, t_state, noise=t_noise
        )
        j_actions_out = model.sample_actions(
            j_images, j_masks, j_tokens, j_token_masks, j_state, noise=j_noise
        )
        report("sample_actions (10 steps)", t_actions_out, j_actions_out)

        # ------------------------------------------------------ training loss
        t_losses = ref.forward(
            t_images,
            t_masks,
            t_tokens,
            t_token_masks,
            t_state,
            t_actions,
            t_noise,
            t_time,
        )
        j_losses = model.losses(
            j_images,
            j_masks,
            j_tokens,
            j_token_masks,
            j_state,
            j_actions,
            j_noise,
            j_time,
        )
        report("training losses", t_losses, j_losses)

    # ------------------------------------------------------------- verdict
    print(
        "\n{:<30} {:>12} {:>12} {:>8}".format("stage", "max|Δ|", "tolerance", "status")
    )
    failed = 0
    for name, abs_diff, _ in results:
        tol = TOLERANCES[name]
        ok = abs_diff <= tol
        failed += not ok
        print(f"{name:<30} {abs_diff:>12.3e} {tol:>12.3e} {'ok' if ok else 'FAIL':>8}")

    print(
        f"\nfirst 6 action dims, first chunk step:\n  torch {t_actions_out[0, 0, :6].cpu().numpy()}\n  jax   {np.asarray(j_actions_out)[0, 0, :6]}"
    )
    print(
        "\nall stages within tolerance"
        if not failed
        else f"\n{failed} stage(s) out of tolerance"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
