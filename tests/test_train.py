"""Training-logic tests on a tiny SmolVLA, so they run on CPU in seconds."""

import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from paris import vla
from paris.training import train

TINY = vla.SmolVLAConfig(
    vision_width=32,
    vision_layers=1,
    vision_heads=2,
    vision_ffn=64,
    patch_size=16,
    image_size=64,  # 4x4 patches -> 1 token per image after pixel shuffle
    width=64,
    num_layers=2,
    num_heads=2,
    num_kv_heads=1,
    head_dim=16,
    ffn=128,
    vocab_size=32,
    chunk_size=4,
    state_dim=6,
    action_dim=6,
    max_state_dim=8,
    max_action_dim=8,
    tokenizer_max_length=4,
)
BATCH = 2


@pytest.fixture
def model():
    return vla.SmolVLA(TINY, rngs=nnx.Rngs(0))


def inputs(rng):
    images = [
        jnp.asarray(
            rng.uniform(-1, 1, (BATCH, 3, TINY.image_size, TINY.image_size)).astype(
                "float32"
            )
        )
    ]
    return dict(
        images=images,
        img_masks=[jnp.ones((BATCH,), bool)],
        tokens=jnp.asarray(
            rng.integers(0, TINY.vocab_size, (BATCH, TINY.tokenizer_max_length)).astype(
                "int32"
            )
        ),
        token_masks=jnp.ones((BATCH, TINY.tokenizer_max_length), bool),
        state=jnp.asarray(
            rng.normal(size=(BATCH, TINY.max_state_dim)).astype("float32")
        ),
        actions=jnp.asarray(
            rng.normal(size=(BATCH, TINY.chunk_size, TINY.max_action_dim)).astype(
                "float32"
            )
        ),
        noise=jnp.asarray(
            rng.normal(size=(BATCH, TINY.chunk_size, TINY.max_action_dim)).astype(
                "float32"
            )
        ),
        time_t=jnp.full((BATCH,), 0.5, jnp.float32),
    )


def test_loss_is_finite_and_ignores_padding(model):
    rng = np.random.default_rng(0)
    kwargs = inputs(rng)
    none_padded = jnp.zeros((BATCH, TINY.chunk_size), bool)
    loss = train.flow_matching_loss(
        model, action_is_pad=none_padded, action_dim=TINY.action_dim, **kwargs
    )
    assert jnp.isfinite(loss) and loss > 0

    # masking the tail must change the loss; masking everything must not divide by zero
    tail_padded = none_padded.at[:, -2:].set(True)
    tail_loss = train.flow_matching_loss(
        model, action_is_pad=tail_padded, action_dim=TINY.action_dim, **kwargs
    )
    assert jnp.isfinite(tail_loss) and not jnp.allclose(loss, tail_loss)
    all_padded = jnp.ones((BATCH, TINY.chunk_size), bool)
    assert jnp.isfinite(
        train.flow_matching_loss(
            model, action_is_pad=all_padded, action_dim=TINY.action_dim, **kwargs
        )
    )


def test_gradients_reach_only_the_expert(model):
    rng = np.random.default_rng(0)
    kwargs = inputs(rng)
    grads = nnx.grad(
        train.flow_matching_loss, argnums=nnx.DiffState(0, train.TRAINABLE)
    )(
        model,
        action_is_pad=jnp.zeros((BATCH, TINY.chunk_size), bool),
        action_dim=TINY.action_dim,
        **kwargs,
    )
    paths = [".".join(map(str, p)) for p, _ in nnx.state(grads).flat_state()]
    assert paths, "no gradients produced"
    assert not any(p.startswith("vlm.") for p in paths), "the VLM must stay frozen"
    assert any(p.startswith("expert.") for p in paths)
    assert "action_out_proj.kernel" in paths


def test_training_reduces_the_loss(model):
    """Overfit one fixed batch: the loss must fall within a handful of steps."""
    rng = np.random.default_rng(0)
    kwargs = inputs(rng)
    pad = jnp.zeros((BATCH, TINY.chunk_size), bool)
    optimizer = nnx.Optimizer(model, optax.adamw(1e-3), wrt=train.TRAINABLE)

    losses = []
    for _ in range(12):
        loss, grads = nnx.value_and_grad(
            train.flow_matching_loss, argnums=nnx.DiffState(0, train.TRAINABLE)
        )(model, action_is_pad=pad, action_dim=TINY.action_dim, **kwargs)
        optimizer.update(model, grads)
        losses.append(float(loss))
    assert (
        losses[-1] < losses[0] * 0.9
    ), f"loss did not drop: {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_checkpoint_round_trip(model, tmp_path):
    rng = np.random.default_rng(0)
    kwargs = inputs(rng)
    pad = jnp.zeros((BATCH, TINY.chunk_size), bool)
    before = train.flow_matching_loss(
        model, action_is_pad=pad, action_dim=TINY.action_dim, **kwargs
    )

    path = str(tmp_path / "ckpt.safetensors")
    train.save_checkpoint(model, path, {"steps": 0})

    fresh = vla.SmolVLA(TINY, rngs=nnx.Rngs(1))  # different init
    train.load_checkpoint(fresh, path)
    # the trained parts now match, so with the same frozen VLM the loss would too; here we
    # only assert the parameters themselves came back bit-exact
    for (path_a, a), (path_b, b) in zip(
        nnx.state(model, train.TRAINABLE).flat_state(),
        nnx.state(fresh, train.TRAINABLE).flat_state(),
        strict=True,
    ):
        assert path_a == path_b
        np.testing.assert_array_equal(np.asarray(a[...]), np.asarray(b[...]))
    assert jnp.isfinite(before)
