"""Read the scripted demonstrations written by `paris.training.collect` into SmolVLA batches.

An episode on disk is `episode_XXXX.npz` (state/action in degrees) plus one mp4 per camera.
A training sample is one frame: the three camera views and the state at time t, and the
next `chunk_size` actions as the target, zero-padded past the end of the episode with a
mask so the loss can ignore the padding (LeRobot calls this `action_is_pad`).

    from paris.training import dataset
    data = dataset.Demos("data/so101_pick")
    batch = data.batch(np.random.default_rng(0), batch_size=8, chunk_size=50)
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import imageio.v3 as iio
import numpy as np


@dataclass
class Episode:
    state: np.ndarray  # [T, 6] degrees
    action: np.ndarray  # [T, 6] degrees, the commanded position targets
    frames: np.ndarray  # [T, n_cam, H, W, 3] uint8


class Demos:
    """Lazy reader over an episode directory; decoded episodes are cached in memory."""

    def __init__(self, root: str, max_episodes: int | None = None):
        with open(os.path.join(root, "meta.json")) as handle:
            self.meta = json.load(handle)
        self.root = root
        self.cameras = list(self.meta["cameras"])
        self.task = self.meta["task"]
        self.paths = sorted(glob.glob(os.path.join(root, "episode_*.npz")))[
            :max_episodes
        ]
        if not self.paths:
            raise FileNotFoundError(f"no episodes in {root}")
        self._cache: dict[int, Episode] = {}

        self.state_mean = np.asarray(self.meta["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(self.meta["state_std"], dtype=np.float32)
        self.action_mean = np.asarray(self.meta["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(self.meta["action_std"], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def episode(self, index: int) -> Episode:
        if index not in self._cache:
            path = self.paths[index]
            with np.load(path) as blob:
                state, action = blob["state"], blob["action"]
            stem = path[: -len(".npz")]
            frames = np.stack(
                [iio.imread(f"{stem}_{camera}.mp4") for camera in self.cameras], axis=1
            )
            self._cache[index] = Episode(
                state=state, action=action, frames=frames[: len(state)]
            )
        return self._cache[index]

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        return (state - self.state_mean) / self.state_std

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        return (action - self.action_mean) / self.action_std

    def unnormalize_action(self, action: np.ndarray) -> np.ndarray:
        return action * self.action_std + self.action_mean

    def sample(self, rng: np.random.Generator, chunk_size: int) -> dict:
        """One normalized training sample: frames, state, action chunk and its padding mask."""
        episode = self.episode(int(rng.integers(len(self))))
        length = len(episode.state)
        t = int(rng.integers(length))

        actions = episode.action[t : t + chunk_size]
        pad = chunk_size - len(actions)
        mask = np.zeros((chunk_size,), dtype=bool)
        if pad:
            # repeat the final command so padded steps are "hold still", and mask them out
            actions = np.concatenate([actions, np.repeat(actions[-1:], pad, axis=0)])
            mask[chunk_size - pad :] = True

        return {
            "frames": episode.frames[t],  # [n_cam, H, W, 3] uint8
            "state": self.normalize_state(episode.state[t]),
            "action": self.normalize_action(actions),
            "action_is_pad": mask,
        }

    def batch(
        self, rng: np.random.Generator, batch_size: int, chunk_size: int = 50
    ) -> dict:
        samples = [self.sample(rng, chunk_size) for _ in range(batch_size)]
        return {key: np.stack([s[key] for s in samples]) for key in samples[0]}
