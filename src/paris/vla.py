"""SmolVLA in JAX / Flax NNX.

A port of LeRobot's SmolVLA (https://huggingface.co/papers/2506.01844), numerically
faithful to `lerobot.policies.smolvla` (checked by `scripts/port_smolvla.py`).

Architecture, for `lerobot/smolvla_base`:

    prefix (text tower, width 960)          suffix (action expert, width 720)
    ┌──────────────────────────────┐        ┌─────────────────────────────┐
    │ 3x image -> SigLIP -> pixel  │        │ noisy action chunk (50x32)  │
    │   shuffle -> 64 tokens each  │        │   + sinusoidal timestep     │
    │ 48 language tokens           │  k/v   │   -> MLP -> 50 tokens       │
    │ 1 state token (state_proj)   │ ─────► │                             │
    │ 16 SmolLM2 layers            │        │ 16 layers, interleaved:     │
    └──────────────────────────────┘        │  even -> joint self-attn    │
                                            │  odd  -> cross-attn to text │
                                            │ -> action_out_proj -> v_t   │
                                            └─────────────────────────────┘

Flow matching: `sample_actions` integrates the velocity field with forward Euler from
t=1 (noise) to t=0 (actions) in `num_steps` steps, reusing one text-tower k/v cache.

Deliberate quirks copied from the reference (do not "fix" these without retraining):
  * RoPE uses theta=10_000, although SmolVLM2's text config says 100_000.
  * Image and language embeddings are scaled by sqrt(width) (openpi heritage).
  * Action tokens attend causally to each other (`att_masks = [1] * chunk_size`).
  * The action expert re-projects the *post-RoPE* text-tower keys/values in cross-attn layers.
  * `nnx.LayerNorm` runs with `use_fast_variance=False`: torch's two-pass variance.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------


def get_intermediate_size(
    hidden_dim: int, ffn_dim_multiplier: int = 4, multiple_of: int = 256
) -> int:
    """Action-expert FFN width, copied from lerobot's `smolvlm_with_expert`."""
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    return multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)


@dataclasses.dataclass(frozen=True)
class SmolVLAConfig:
    """Sizes of `lerobot/smolvla_base` (SmolVLM2-500M-Video-Instruct + action expert)."""

    # vision tower (SigLIP-style)
    vision_width: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    vision_ffn: int = 3072
    patch_size: int = 16
    image_size: int = 512
    vision_eps: float = 1e-6
    pixel_shuffle_factor: int = 4

    # VLM text tower (SmolLM2), truncated to `num_layers` of its 32 layers
    width: int = 960
    num_layers: int = 16
    num_heads: int = 15
    num_kv_heads: int = 5
    head_dim: int = 64
    ffn: int = 2560
    vocab_size: int = 49280
    rms_eps: float = 1e-5
    # NOT text_config.rope_theta (100_000); see the module docstring
    rope_theta: float = 10_000.0

    # action expert
    expert_width_multiplier: float = 0.75
    self_attn_every_n_layers: int = 2

    # policy
    chunk_size: int = 50
    state_dim: int = 6
    action_dim: int = 6
    max_state_dim: int = 32
    max_action_dim: int = 32
    num_steps: int = 10
    min_period: float = 4e-3
    max_period: float = 4.0
    tokenizer_max_length: int = 48
    resize_to: tuple[int, int] = (512, 512)  # (height, width)

    @property
    def expert_width(self) -> int:
        return int(self.width * self.expert_width_multiplier)

    @property
    def expert_ffn(self) -> int:
        return get_intermediate_size(self.expert_width)

    @property
    def kv_width(self) -> int:
        """Width of a flattened k/v tensor: what the expert cross-attends to."""
        return self.num_kv_heads * self.head_dim

    @property
    def tokens_per_image(self) -> int:
        patches = (self.image_size // self.patch_size) ** 2
        return patches // self.pixel_shuffle_factor**2

    def is_self_attn(self, layer_idx: int) -> bool:
        """Even layers attend jointly over [prefix; suffix]; odd layers cross-attend."""
        return layer_idx % self.self_attn_every_n_layers == 0

    @classmethod
    def from_lerobot_json(cls, raw: dict) -> SmolVLAConfig:
        """Build from a `lerobot` policy `config.json`, rejecting variants we do not port."""
        unsupported = {
            "attention_mode": "cross_attn",
            "add_image_special_tokens": False,
            "empty_cameras": 0,
            "adapt_to_pi_aloha": False,
            "num_expert_layers": 0,  # 0/-1 means "as many layers as the VLM"
        }
        for key, expected in unsupported.items():
            if key in raw and raw[key] != expected:
                raise NotImplementedError(
                    f"{key}={raw[key]!r} is not ported (expected {expected!r})"
                )
        if raw.get("prefix_length", 0) > 0:
            raise NotImplementedError(
                "prefix_length > 0 (prefix padding) is not ported"
            )

        return cls(
            num_layers=raw.get("num_vlm_layers", 16),
            self_attn_every_n_layers=raw.get("self_attn_every_n_layers", 2),
            expert_width_multiplier=raw.get("expert_width_multiplier", 0.75),
            chunk_size=raw.get("chunk_size", 50),
            state_dim=raw["input_features"]["observation.state"]["shape"][0],
            action_dim=raw["output_features"]["action"]["shape"][0],
            max_state_dim=raw.get("max_state_dim", 32),
            max_action_dim=raw.get("max_action_dim", 32),
            num_steps=raw.get("num_steps", 10),
            min_period=raw.get("min_period", 4e-3),
            max_period=raw.get("max_period", 4.0),
            tokenizer_max_length=raw.get("tokenizer_max_length", 48),
            resize_to=tuple(raw.get("resize_imgs_with_padding", (512, 512))[::-1]),
        )


# --------------------------------------------------------------------------------------
# functional pieces
# --------------------------------------------------------------------------------------


def apply_rope(x: jax.Array, positions: jax.Array, theta: float) -> jax.Array:
    """Rotary embedding on [B, L, H, D] with integer `positions` [B, L]."""
    d_half = x.shape[-1] // 2
    freq_exponents = (2.0 / x.shape[-1]) * jnp.arange(d_half, dtype=jnp.float32)
    timescale = theta**freq_exponents
    radians = positions.astype(jnp.float32)[..., None] / timescale  # [B, L, D/2]
    sin, cos = jnp.sin(radians)[:, :, None, :], jnp.cos(radians)[:, :, None, :]
    x1, x2 = jnp.split(x.astype(jnp.float32), 2, axis=-1)
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(
        x.dtype
    )


def attend(q: jax.Array, k: jax.Array, v: jax.Array, mask: jax.Array) -> jax.Array:
    """Eager attention. q [B,Lq,H,D], k/v [B,Lk,Hkv,D], bool mask [B,Lq,Lk] -> [B,Lq,H*D]."""
    b, lq, h, d = q.shape
    kv_heads = k.shape[2]
    if h != kv_heads:  # grouped query attention: repeat each kv head into its group
        k = jnp.repeat(k, h // kv_heads, axis=2)
        v = jnp.repeat(v, h // kv_heads, axis=2)

    logits = (
        jnp.einsum("blhd,bshd->bhls", q.astype(jnp.float32), k.astype(jnp.float32))
        * d**-0.5
    )
    logits = jnp.where(mask[:, None], logits, jnp.finfo(jnp.float32).min)
    probs = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("bhls,bshd->blhd", probs.astype(v.dtype), v)
    return out.reshape(b, lq, h * d)


def make_att_2d_masks(pad_masks: jax.Array, att_masks: jax.Array) -> jax.Array:
    """big_vision `mask_ar` logic: token i sees token j iff cumsum(ar)[j] <= cumsum(ar)[i]."""
    cumsum = jnp.cumsum(att_masks.astype(jnp.int32), axis=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d & pad_2d


def sinusoidal_time_embedding(
    time: jax.Array, dim: int, min_period: float, max_period: float
) -> jax.Array:
    """openpi's `create_sinusoidal_pos_embedding` for scalar timesteps [B] -> [B, dim].

    The periods are computed in float64 on the host (as the reference does) and only the
    outer product with `time` runs in float32.
    """
    fraction = np.linspace(0.0, 1.0, dim // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** fraction
    scaling = jnp.asarray(1.0 / period * 2 * math.pi, dtype=jnp.float32)
    sin_input = scaling[None, :] * time.astype(jnp.float32)[:, None]
    return jnp.concatenate([jnp.sin(sin_input), jnp.cos(sin_input)], axis=1)


def pad_vector(x: jax.Array, dim: int) -> jax.Array:
    """Zero-pad the last axis to `dim` (state/action are padded to 32 for the base model)."""
    if x.shape[-1] >= dim:
        return x
    return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, dim - x.shape[-1])])


def resize_with_pad(
    images: jax.Array, height: int, width: int, pad_value: float = 0.0
) -> jax.Array:
    """Aspect-preserving resize of [B, C, H, W], padding LEFT and TOP (SmolVLA convention)."""
    cur_h, cur_w = images.shape[2:]
    if (cur_h, cur_w) == (height, width):
        return images
    ratio = max(cur_w / width, cur_h / height)
    new_h, new_w = int(cur_h / ratio), int(cur_w / ratio)
    resized = jax.image.resize(
        images, (*images.shape[:2], new_h, new_w), method="bilinear", antialias=False
    )
    pad = [(0, 0), (0, 0), (max(0, height - new_h), 0), (max(0, width - new_w), 0)]
    return jnp.pad(resized, pad, constant_values=pad_value)


# --------------------------------------------------------------------------------------
# transformer blocks
# --------------------------------------------------------------------------------------


class Attention(nnx.Module):
    """q/k/v/o projections only: the attention itself is driven by the enclosing module.

    `kv_width` differs from `width` in the expert's cross-attention layers, whose k/v
    projections consume the text tower's flattened k/v instead of their own hidden states.
    """

    def __init__(
        self,
        width: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        kv_width: int | None = None,
        use_bias: bool = False,
        rngs: nnx.Rngs,
        param_dtype: jnp.dtype,
    ):
        linear = functools.partial(
            nnx.Linear, use_bias=use_bias, param_dtype=param_dtype, rngs=rngs
        )
        self.head_dim = head_dim
        self.q_proj = linear(width, num_heads * head_dim)
        self.k_proj = linear(kv_width or width, num_kv_heads * head_dim)
        self.v_proj = linear(kv_width or width, num_kv_heads * head_dim)
        self.o_proj = linear(num_heads * head_dim, width)

    def heads(self, x: jax.Array) -> jax.Array:
        return x.reshape(*x.shape[:-1], -1, self.head_dim)

    def qkv(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return (
            self.heads(self.q_proj(x)),
            self.heads(self.k_proj(x)),
            self.heads(self.v_proj(x)),
        )


class MLP(nnx.Module):
    """SwiGLU feed-forward (SmolLM2 / action expert)."""

    def __init__(self, width: int, ffn: int, *, rngs: nnx.Rngs, param_dtype: jnp.dtype):
        linear = functools.partial(
            nnx.Linear, use_bias=False, param_dtype=param_dtype, rngs=rngs
        )
        self.gate_proj = linear(width, ffn)
        self.up_proj = linear(width, ffn)
        self.down_proj = linear(ffn, width)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.down_proj(jax.nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nnx.Module):
    """Llama-style block. `__call__` only does the post-attention half of the block."""

    def __init__(
        self,
        cfg: SmolVLAConfig,
        width: int,
        ffn: int,
        *,
        kv_width: int | None = None,
        rngs: nnx.Rngs,
        param_dtype: jnp.dtype,
    ):
        norm = functools.partial(
            nnx.RMSNorm, epsilon=cfg.rms_eps, param_dtype=param_dtype, rngs=rngs
        )
        self.input_layernorm = norm(width)
        self.self_attn = Attention(
            width,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            kv_width=kv_width,
            rngs=rngs,
            param_dtype=param_dtype,
        )
        self.post_attention_layernorm = norm(width)
        self.mlp = MLP(width, ffn, rngs=rngs, param_dtype=param_dtype)

    def __call__(self, hidden: jax.Array, att_output: jax.Array) -> jax.Array:
        hidden = hidden + self.self_attn.o_proj(att_output)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class VisionMLP(nnx.Module):
    """SigLIP feed-forward: two biased projections around a tanh-approximated GELU."""

    def __init__(self, cfg: SmolVLAConfig, *, rngs: nnx.Rngs, param_dtype: jnp.dtype):
        linear = functools.partial(nnx.Linear, param_dtype=param_dtype, rngs=rngs)
        self.fc1 = linear(cfg.vision_width, cfg.vision_ffn)
        self.fc2 = linear(cfg.vision_ffn, cfg.vision_width)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fc2(jax.nn.gelu(self.fc1(x), approximate=True))


class VisionLayer(nnx.Module):
    """SigLIP block: bidirectional attention, GELU MLP, pre-norms with bias."""

    def __init__(self, cfg: SmolVLAConfig, *, rngs: nnx.Rngs, param_dtype: jnp.dtype):
        norm = functools.partial(
            nnx.LayerNorm,
            epsilon=cfg.vision_eps,
            use_fast_variance=False,  # torch's two-pass variance
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.layer_norm1 = norm(cfg.vision_width)
        self.self_attn = Attention(
            cfg.vision_width,
            cfg.vision_heads,
            cfg.vision_heads,
            cfg.vision_width // cfg.vision_heads,
            use_bias=True,
            rngs=rngs,
            param_dtype=param_dtype,
        )
        self.layer_norm2 = norm(cfg.vision_width)
        self.mlp = VisionMLP(cfg, rngs=rngs, param_dtype=param_dtype)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = self.layer_norm1(x)
        q, k, v = self.self_attn.qkv(h)
        mask = jnp.ones((x.shape[0], x.shape[1], x.shape[1]), dtype=bool)
        x = x + self.self_attn.o_proj(attend(q, k, v, mask))
        return x + self.mlp(self.layer_norm2(x))


class VisionTower(nnx.Module):
    """SigLIP encoder + pixel-shuffle connector: [B,3,512,512] -> [B, 64, width]."""

    def __init__(self, cfg: SmolVLAConfig, *, rngs: nnx.Rngs, param_dtype: jnp.dtype):
        self.cfg = cfg
        # the patch "conv" is a matmul over flattened non-overlapping patches
        self.patch_embedding = nnx.Linear(
            3 * cfg.patch_size**2, cfg.vision_width, param_dtype=param_dtype, rngs=rngs
        )
        self.pos_embedding = nnx.Embed(
            (cfg.image_size // cfg.patch_size) ** 2,
            cfg.vision_width,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.layers = nnx.data(
            [
                VisionLayer(cfg, rngs=rngs, param_dtype=param_dtype)
                for _ in range(cfg.vision_layers)
            ]
        )
        self.post_layernorm = nnx.LayerNorm(
            cfg.vision_width,
            epsilon=cfg.vision_eps,
            use_fast_variance=False,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.connector = nnx.Linear(
            cfg.vision_width * cfg.pixel_shuffle_factor**2,
            cfg.width,
            use_bias=False,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def patchify(self, images: jax.Array) -> jax.Array:
        b, c, h, w = images.shape
        p = self.cfg.patch_size
        x = images.reshape(b, c, h // p, p, w // p, p)
        x = x.transpose(0, 2, 4, 1, 3, 5)  # [B,gh,gw,C,p,p] as Conv2d packs its weights
        return x.reshape(b, (h // p) * (w // p), c * p * p)

    def pixel_shuffle(self, x: jax.Array) -> jax.Array:
        """Trade spatial resolution for width: 1024 tokens of 768 -> 64 tokens of 12288."""
        f = self.cfg.pixel_shuffle_factor
        b, seq, dim = x.shape
        side = int(round(math.sqrt(seq)))
        x = x.reshape(b, side, side // f, dim * f)
        x = x.transpose(0, 2, 1, 3)
        x = x.reshape(b, side // f, side // f, dim * f * f)
        x = x.transpose(0, 2, 1, 3)
        return x.reshape(b, seq // (f * f), dim * f * f)

    def __call__(self, images: jax.Array) -> jax.Array:
        x = self.patch_embedding(self.patchify(images))
        x = x + self.pos_embedding(jnp.arange(x.shape[1]))
        for layer in self.layers:
            x = layer(x)
        x = self.post_layernorm(x)
        return self.connector(self.pixel_shuffle(x))


class TextTower(nnx.Module):
    """A stack of `DecoderLayer`s plus the final norm (VLM text tower or action expert)."""

    def __init__(self, layers: list[DecoderLayer], norm: nnx.RMSNorm):
        self.layers = nnx.data(layers)
        self.norm = norm


class VLM(nnx.Module):
    """SmolVLM2: SigLIP vision tower + connector, token embeddings, and the text tower.

    Mirrors the checkpoint's own grouping (`vlm.model.vision_model`, `vlm.model.connector`,
    `vlm.model.text_model`), so the loader's prefix table is a straight rename.
    """

    def __init__(self, cfg: SmolVLAConfig, *, rngs: nnx.Rngs, param_dtype: jnp.dtype):
        self.vision = VisionTower(cfg, rngs=rngs, param_dtype=param_dtype)
        self.embed_tokens = nnx.Embed(
            cfg.vocab_size, cfg.width, param_dtype=param_dtype, rngs=rngs
        )
        self.text = TextTower(
            [
                DecoderLayer(
                    cfg, cfg.width, cfg.ffn, rngs=rngs, param_dtype=param_dtype
                )
                for _ in range(cfg.num_layers)
            ],
            nnx.RMSNorm(
                cfg.width, epsilon=cfg.rms_eps, param_dtype=param_dtype, rngs=rngs
            ),
        )


# --------------------------------------------------------------------------------------
# the policy
# --------------------------------------------------------------------------------------

KVCache = list[tuple[jax.Array, jax.Array]]


class SmolVLA(nnx.Module):
    def __init__(
        self,
        cfg: SmolVLAConfig,
        *,
        rngs: nnx.Rngs,
        param_dtype: jnp.dtype = jnp.float32,
    ):
        self.cfg = cfg
        linear = functools.partial(nnx.Linear, param_dtype=param_dtype, rngs=rngs)
        norm = functools.partial(
            nnx.RMSNorm, epsilon=cfg.rms_eps, param_dtype=param_dtype, rngs=rngs
        )

        self.vlm = VLM(cfg, rngs=rngs, param_dtype=param_dtype)
        # cross-attention layers project the text tower's k/v, so their k/v inputs are narrower
        self.expert = TextTower(
            [
                DecoderLayer(
                    cfg,
                    cfg.expert_width,
                    cfg.expert_ffn,
                    kv_width=None if cfg.is_self_attn(i) else cfg.kv_width,
                    rngs=rngs,
                    param_dtype=param_dtype,
                )
                for i in range(cfg.num_layers)
            ],
            norm(cfg.expert_width),
        )

        self.state_proj = linear(cfg.max_state_dim, cfg.width)
        self.action_in_proj = linear(cfg.max_action_dim, cfg.expert_width)
        self.action_out_proj = linear(cfg.expert_width, cfg.max_action_dim)
        self.action_time_mlp_in = linear(2 * cfg.expert_width, cfg.expert_width)
        self.action_time_mlp_out = linear(cfg.expert_width, cfg.expert_width)

    # -- embedding ---------------------------------------------------------------------

    def embed_prefix(
        self,
        images: list[jax.Array],
        img_masks: list[jax.Array],
        lang_tokens: jax.Array,
        lang_masks: jax.Array,
        state: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """[images..., language, state] -> embeddings, pad mask, attention-rule mask."""
        embs, pad_masks, att_masks = [], [], []

        for img, img_mask in zip(images, img_masks, strict=True):
            img_emb = self.vlm.vision(img) * math.sqrt(self.cfg.width)
            embs.append(img_emb)
            pad_masks.append(jnp.broadcast_to(img_mask[:, None], img_emb.shape[:2]))
            att_masks += [0] * img_emb.shape[1]

        lang_emb = self.vlm.embed_tokens(lang_tokens) * math.sqrt(self.cfg.width)
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        state_emb = self.state_proj(state)[:, None, :]
        embs.append(state_emb)
        pad_masks.append(jnp.ones(state_emb.shape[:2], dtype=bool))
        att_masks += [1]  # images and language must not attend to state or actions

        prefix = jnp.concatenate(embs, axis=1)
        prefix_pad = jnp.concatenate(pad_masks, axis=1).astype(bool)
        prefix_att = jnp.broadcast_to(jnp.asarray(att_masks)[None], prefix_pad.shape)
        return prefix, prefix_pad, prefix_att

    def embed_suffix(
        self, noisy_actions: jax.Array, timestep: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Fuse the noisy action chunk with the flow-matching timestep."""
        action_emb = self.action_in_proj(noisy_actions)
        time_emb = sinusoidal_time_embedding(
            timestep, self.cfg.expert_width, self.cfg.min_period, self.cfg.max_period
        ).astype(action_emb.dtype)
        time_emb = jnp.broadcast_to(time_emb[:, None, :], action_emb.shape)

        x = self.action_time_mlp_in(jnp.concatenate([action_emb, time_emb], axis=-1))
        x = self.action_time_mlp_out(jax.nn.silu(x))

        pad_masks = jnp.ones(x.shape[:2], dtype=bool)
        att_masks = jnp.ones(x.shape[:2], dtype=jnp.int32)  # -> causal within the chunk
        return x, pad_masks, att_masks

    # -- attention plumbing ------------------------------------------------------------

    def _cross_attn_kv(self, layer: DecoderLayer, keys: jax.Array, values: jax.Array):
        """Re-project the text tower's (post-RoPE) k/v into the expert's smaller k/v space."""
        attn = layer.self_attn
        flat_k = keys.reshape(*keys.shape[:2], -1)
        flat_v = values.reshape(*values.shape[:2], -1)
        return attn.heads(attn.k_proj(flat_k)), attn.heads(attn.v_proj(flat_v))

    def prefill(
        self, prefix_embs: jax.Array, mask_2d: jax.Array, positions: jax.Array
    ) -> KVCache:
        """Run the text tower over the prefix and keep the per-layer post-RoPE k/v."""
        x, cache = prefix_embs, []
        for layer in self.vlm.text.layers:
            q, k, v = layer.self_attn.qkv(layer.input_layernorm(x))
            q = apply_rope(q, positions, self.cfg.rope_theta)
            k = apply_rope(k, positions, self.cfg.rope_theta)
            cache.append((k, v))
            x = layer(x, attend(q, k, v, mask_2d))
        return cache

    def denoise_step(
        self,
        cache: KVCache,
        prefix_pad_masks: jax.Array,
        x_t: jax.Array,
        timestep: jax.Array,
    ) -> jax.Array:
        """One flow-matching velocity evaluation against a cached prefix."""
        suffix, suffix_pad, suffix_att = self.embed_suffix(x_t, timestep)
        batch, suffix_len = suffix.shape[:2]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_block = jnp.broadcast_to(
            prefix_pad_masks[:, None, :], (batch, suffix_len, prefix_len)
        )
        full_mask = jnp.concatenate(
            [prefix_block, make_att_2d_masks(suffix_pad, suffix_att)], axis=2
        )
        positions = (
            jnp.sum(prefix_pad_masks, axis=-1)[:, None]
            + jnp.cumsum(suffix_pad, axis=1)
            - 1
        )

        x = suffix
        for i, layer in enumerate(self.expert.layers):
            h = layer.input_layernorm(x)
            if self.cfg.is_self_attn(i):
                q, k, v = layer.self_attn.qkv(h)
                q = apply_rope(q, positions, self.cfg.rope_theta)
                k = apply_rope(k, positions, self.cfg.rope_theta)
                prefix_k, prefix_v = cache[i]
                k = jnp.concatenate([prefix_k, k], axis=1)
                v = jnp.concatenate([prefix_v, v], axis=1)
                att_output = attend(q, k, v, full_mask)
            else:
                q = layer.self_attn.heads(layer.self_attn.q_proj(h))
                q = apply_rope(
                    q,
                    positions - positions.min(axis=1, keepdims=True),
                    self.cfg.rope_theta,
                )
                k, v = self._cross_attn_kv(layer, *cache[i])
                att_output = attend(q, k, v, prefix_block)
            x = layer(x, att_output)

        out = self.expert.norm(x)[:, -self.cfg.chunk_size :]
        return self.action_out_proj(out.astype(jnp.float32))

    def forward_both(
        self,
        prefix_embs: jax.Array,
        suffix_embs: jax.Array,
        mask_2d: jax.Array,
        positions: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Single cacheless pass with both streams (used for training)."""
        prefix_len = prefix_embs.shape[1]
        prefix_pos, suffix_pos = positions[:, :prefix_len], positions[:, prefix_len:]
        suffix_pos = suffix_pos - suffix_pos.min(axis=1, keepdims=True)

        xp, xs = prefix_embs, suffix_embs
        for i, (text_layer, expert_layer) in enumerate(
            zip(self.vlm.text.layers, self.expert.layers, strict=True)
        ):
            hp, hs = text_layer.input_layernorm(xp), expert_layer.input_layernorm(xs)
            if self.cfg.is_self_attn(i):
                qp, kp, vp = text_layer.self_attn.qkv(hp)
                qs, ks, vs = expert_layer.self_attn.qkv(hs)
                q = apply_rope(
                    jnp.concatenate([qp, qs], axis=1), positions, self.cfg.rope_theta
                )
                k = apply_rope(
                    jnp.concatenate([kp, ks], axis=1), positions, self.cfg.rope_theta
                )
                v = jnp.concatenate([vp, vs], axis=1)
                att = attend(q, k, v, mask_2d)
                att_p, att_s = att[:, :prefix_len], att[:, prefix_len:]
            else:
                qp, kp, vp = text_layer.self_attn.qkv(hp)
                qp = apply_rope(qp, prefix_pos, self.cfg.rope_theta)
                kp = apply_rope(kp, prefix_pos, self.cfg.rope_theta)
                att_p = attend(qp, kp, vp, mask_2d[:, :prefix_len, :prefix_len])

                qs = apply_rope(
                    expert_layer.self_attn.heads(expert_layer.self_attn.q_proj(hs)),
                    suffix_pos,
                    self.cfg.rope_theta,
                )
                ks, vs = self._cross_attn_kv(expert_layer, kp, vp)
                att_s = attend(qs, ks, vs, mask_2d[:, prefix_len:, :prefix_len])
            xp, xs = text_layer(xp, att_p), expert_layer(xs, att_s)

        return self.vlm.text.norm(xp), self.expert.norm(xs)

    # -- inference / training ----------------------------------------------------------

    def sample_actions(
        self,
        images: list[jax.Array],
        img_masks: list[jax.Array],
        lang_tokens: jax.Array,
        lang_masks: jax.Array,
        state: jax.Array,
        noise: jax.Array | None = None,
        key: jax.Array | None = None,
    ) -> jax.Array:
        """Forward-Euler integration from noise to a chunk [B, chunk_size, max_action_dim]."""
        if noise is None:
            if key is None:
                raise ValueError("pass either `noise` or a PRNG `key`")
            shape = (state.shape[0], self.cfg.chunk_size, self.cfg.max_action_dim)
            noise = jax.random.normal(key, shape, dtype=jnp.float32)

        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state
        )
        prefix_mask = make_att_2d_masks(prefix_pad, prefix_att)
        prefix_positions = jnp.cumsum(prefix_pad, axis=1) - 1
        cache = self.prefill(prefix_embs, prefix_mask, prefix_positions)

        dt = -1.0 / self.cfg.num_steps
        x_t = noise
        for step in range(self.cfg.num_steps):
            t = jnp.full((noise.shape[0],), 1.0 + step * dt, dtype=jnp.float32)
            x_t = x_t + dt * self.denoise_step(cache, prefix_pad, x_t, t)
        return x_t

    def losses(
        self,
        images: list[jax.Array],
        img_masks: list[jax.Array],
        lang_tokens: jax.Array,
        lang_masks: jax.Array,
        state: jax.Array,
        actions: jax.Array,
        noise: jax.Array,
        time: jax.Array,
    ) -> jax.Array:
        """Per-element flow-matching squared error [B, chunk_size, max_action_dim]."""
        t = time[:, None, None]
        x_t = t * noise + (1 - t) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state
        )
        suffix_embs, suffix_pad, suffix_att = self.embed_suffix(x_t, time)

        pad_masks = jnp.concatenate([prefix_pad, suffix_pad], axis=1)
        att_masks = jnp.concatenate([prefix_att, suffix_att], axis=1)
        mask_2d = make_att_2d_masks(pad_masks, att_masks)
        positions = jnp.cumsum(pad_masks, axis=1) - 1

        _, suffix_out = self.forward_both(prefix_embs, suffix_embs, mask_2d, positions)
        v_t = self.action_out_proj(
            suffix_out[:, -self.cfg.chunk_size :].astype(jnp.float32)
        )
        return jnp.square(u_t - v_t)


# --------------------------------------------------------------------------------------
# weight loading
# --------------------------------------------------------------------------------------

_VLM = "model.vlm_with_expert.vlm.model."
_EXPERT = "model.vlm_with_expert.lm_expert."

# nnx module path -> lerobot state-dict prefix. Below the prefix our attribute names
# match theirs (q_proj, mlp.gate_proj, input_layernorm, fc1, ...), except the vision
# tower's `o_proj` -> `out_proj`, handled in `_torch_key`.
_PREFIXES = {
    "vlm.vision.patch_embedding": _VLM + "vision_model.embeddings.patch_embedding",
    "vlm.vision.pos_embedding": _VLM + "vision_model.embeddings.position_embedding",
    "vlm.vision.layers": _VLM + "vision_model.encoder.layers",
    "vlm.vision.post_layernorm": _VLM + "vision_model.post_layernorm",
    "vlm.vision.connector": _VLM + "connector.modality_projection.proj",
    "vlm.embed_tokens": _VLM + "text_model.embed_tokens",
    "vlm.text.layers": _VLM + "text_model.layers",
    "vlm.text.norm": _VLM + "text_model.norm",
    "expert.layers": _EXPERT + "layers",
    "expert.norm": _EXPERT + "norm",
    "state_proj": "model.state_proj",
    "action_in_proj": "model.action_in_proj",
    "action_out_proj": "model.action_out_proj",
    "action_time_mlp_in": "model.action_time_mlp_in",
    "action_time_mlp_out": "model.action_time_mlp_out",
}
_PARAMS = {"kernel": "weight", "scale": "weight", "embedding": "weight", "bias": "bias"}

# the VLM's language head is unused by the policy
_IGNORED = frozenset({"model.vlm_with_expert.vlm.lm_head.weight"})


def _torch_key(path: tuple) -> str:
    """('vlm','text','layers',3,'self_attn','q_proj','kernel') -> '...layers.3.self_attn.q_proj.weight'."""
    parts = [str(p) for p in path]
    for depth in (3, 2, 1):  # longest matching module prefix wins
        prefix = ".".join(parts[:depth])
        if prefix in _PREFIXES:
            middle = parts[depth:-1]
            if prefix == "vlm.vision.layers":
                middle = ["out_proj" if m == "o_proj" else m for m in middle]
            return ".".join([_PREFIXES[prefix], *middle, _PARAMS[parts[-1]]])
    raise KeyError(f"no lerobot key for nnx path {path}")


def _to_nnx(tensor: jax.Array, param_name: str) -> jax.Array:
    """torch stores Linear kernels as [out, in] (and the patch conv as [out, c, ph, pw])."""
    if param_name == "kernel":
        return tensor.reshape(tensor.shape[0], -1).T
    return tensor


def _fetch(repo_id: str, filename: str, revision: str | None = None) -> str:
    if os.path.isdir(repo_id):
        return os.path.join(repo_id, filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id, filename, revision=revision)


def load_smolvla(
    repo_id: str = "lerobot/smolvla_base",
    *,
    dtype: jnp.dtype = jnp.float32,
    revision: str | None = None,
) -> SmolVLA:
    """Load a LeRobot SmolVLA checkpoint (Hub repo id or local directory) into JAX.

    The `lerobot/smolvla_base` weights are bfloat16 for the transformer and float32 for
    the action projections; everything is cast to `dtype` (float32 by default). The model
    is built abstractly with `nnx.eval_shape`, so no parameter is ever randomly
    initialised: every leaf must be found in the checkpoint, and every checkpoint tensor
    must be consumed.
    """
    from safetensors.flax import load_file

    with open(_fetch(repo_id, "config.json", revision)) as f:
        cfg = SmolVLAConfig.from_lerobot_json(json.load(f))
    tensors = load_file(_fetch(repo_id, "model.safetensors", revision))

    model = nnx.eval_shape(lambda: SmolVLA(cfg, rngs=nnx.Rngs(0), param_dtype=dtype))
    abstract = nnx.state(model).flat_state()

    values, used = [], set()
    for path, leaf in abstract:
        key = _torch_key(path)
        if key not in tensors:
            raise KeyError(
                f"{'.'.join(map(str, path))} <- missing checkpoint key {key}"
            )
        value = _to_nnx(tensors[key].astype(dtype), str(path[-1]))
        if value.shape != leaf.shape:
            raise ValueError(f"{key}: checkpoint {value.shape} != model {leaf.shape}")
        values.append(nnx.Param(value))
        used.add(key)

    unused = set(tensors) - used - set(_IGNORED)
    if unused:
        raise ValueError(f"unused checkpoint tensors: {sorted(unused)}")

    filled = nnx.statelib.FlatState.from_sorted_keys_values(abstract.paths, values)
    nnx.update(model, filled.to_nested_state())
    return model


def main():
    m = SmolVLA(SmolVLAConfig(), rngs=nnx.Rngs(0))
    len(jax.tree.leaves(nnx.state(m, nnx.Param)))
