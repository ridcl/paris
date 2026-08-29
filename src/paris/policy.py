"""SmolVLA as a policy: model + normalization + task tokens behind one callable.

    policy = Policy("pick up the red cube and lift it",
                    checkpoint="output/smolvla_so101.safetensors")
    actions_deg = policy(images, state_deg, jax.random.key(0))   # [chunk_size, 6]

Without a checkpoint this is `lerobot/smolvla_base` with its SO100 pretraining statistics,
which has never seen this scene. With one it is the finetuned expert plus the dataset
statistics training used - the two have to travel together, because the network only ever
saw inputs normalized that way.
"""

from __future__ import annotations

import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from paris import sim, vla


class Policy:
    """SmolVLA behind a `(images, state_deg) -> [chunk, 6] degrees` interface."""

    VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # supplies the tokenizer

    def __init__(
        self,
        task: str,
        repo_id: str = "lerobot/smolvla_base",
        checkpoint: str | None = None,
    ):
        from transformers import AutoTokenizer

        self.model = vla.load_smolvla(repo_id)
        self.cfg = self.model.cfg
        if checkpoint is None:
            stats = self._base_stats(repo_id)
        else:
            from paris.training.train import load_checkpoint

            load_checkpoint(self.model, checkpoint)
            stats = self._checkpoint_stats(checkpoint, task)
        self.state_mean, self.state_std, self.action_mean, self.action_std = stats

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
    def _base_stats(repo_id: str) -> tuple[np.ndarray, ...]:
        """Normalization for the un-finetuned model, from its own preprocessor.

        `smolvla_base` carries three action buffers (`so100`, `so100-red`, `so100-blue`)
        and no state statistics at all, so the action statistics stand in for the state
        too: for a joint-position policy both are the same physical quantity.
        """
        from safetensors.numpy import load_file

        path = vla._fetch(
            repo_id, "policy_preprocessor_step_5_normalizer_processor.safetensors"
        )
        stats = load_file(path)
        mean, std = stats["so100.buffer.action.mean"], stats["so100.buffer.action.std"]
        return mean, std, mean, std

    @staticmethod
    def _checkpoint_stats(checkpoint: str, task: str) -> tuple[np.ndarray, ...]:
        """Dataset statistics from the sidecar json `train.save_checkpoint` writes."""
        with open(f"{os.path.splitext(checkpoint)[0]}.json") as handle:
            info = json.load(handle)
        print(
            f"loaded {checkpoint}: {info['steps']} steps on {info['data']},"
            f" final loss {info['final_loss']:.4f}"
        )
        if info["task"] != task:
            print(f"  note: trained on task {info['task']!r}, running with {task!r}")
        return tuple(
            np.asarray(info[key], dtype=np.float32)
            for key in ("state_mean", "state_std", "action_mean", "action_std")
        )

    def __call__(
        self, images: list[jax.Array], state_deg: np.ndarray, key
    ) -> np.ndarray:
        state = (state_deg - self.state_mean) / self.state_std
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
        return actions * self.action_std + self.action_mean
