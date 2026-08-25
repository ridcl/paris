"""Unit tests for the demo reader: shapes, normalization, and action-chunk padding."""

import json

import imageio.v3 as iio
import numpy as np
import pytest

from paris.training import dataset as dataset_lib

CAMERAS = ("front", "side", "wrist")
LENGTH, SIZE, JOINTS = 12, 32, 6


@pytest.fixture
def demo_dir(tmp_path):
    """Two synthetic episodes on disk, in exactly the layout `collect.py` writes."""
    rng = np.random.default_rng(0)
    states, actions = [], []
    for episode in range(2):
        state = rng.normal(size=(LENGTH, JOINTS)).astype(np.float32)
        action = rng.normal(size=(LENGTH, JOINTS)).astype(np.float32)
        states.append(state)
        actions.append(action)
        stem = tmp_path / f"episode_{episode:04d}"
        np.savez(f"{stem}.npz", state=state, action=action)
        frames = rng.integers(0, 255, (LENGTH, SIZE, SIZE, 3), dtype=np.uint8)
        for camera in CAMERAS:
            iio.imwrite(f"{stem}_{camera}.mp4", frames, fps=30, codec="libx264")

    all_states, all_actions = np.concatenate(states), np.concatenate(actions)
    meta = {
        "task": "pick up the red cube and lift it",
        "fps": 30,
        "cameras": list(CAMERAS),
        "joints": [f"j{i}" for i in range(JOINTS)],
        "state_mean": all_states.mean(0).tolist(),
        "state_std": (all_states.std(0) + 1e-6).tolist(),
        "action_mean": all_actions.mean(0).tolist(),
        "action_std": (all_actions.std(0) + 1e-6).tolist(),
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path


def test_reads_episodes(demo_dir):
    demos = dataset_lib.Demos(str(demo_dir))
    assert len(demos) == 2
    episode = demos.episode(0)
    assert episode.state.shape == (LENGTH, JOINTS)
    assert episode.frames.shape == (LENGTH, len(CAMERAS), SIZE, SIZE, 3)
    assert episode.frames.dtype == np.uint8


def test_normalization_round_trips(demo_dir):
    demos = dataset_lib.Demos(str(demo_dir))
    action = demos.episode(0).action
    restored = demos.unnormalize_action(demos.normalize_action(action))
    np.testing.assert_allclose(restored, action, atol=1e-4)


def test_batch_shapes_and_chunk_padding(demo_dir):
    demos = dataset_lib.Demos(str(demo_dir))
    chunk = 8
    batch = demos.batch(np.random.default_rng(0), batch_size=4, chunk_size=chunk)
    assert batch["frames"].shape == (4, len(CAMERAS), SIZE, SIZE, 3)
    assert batch["state"].shape == (4, JOINTS)
    assert batch["action"].shape == (4, chunk, JOINTS)
    assert batch["action_is_pad"].shape == (4, chunk)

    # a sample at the very end of an episode must be padded, and the padding holds still
    rng = np.random.default_rng(1)
    padded = [demos.sample(rng, chunk) for _ in range(40)]
    padded = [s for s in padded if s["action_is_pad"].any()]
    assert padded, "no padded samples drawn from 12-step episodes with a chunk of 8"
    for sample in padded:
        mask = sample["action_is_pad"]
        assert mask[-1] and not mask[0]  # padding is a suffix
        first_pad = int(np.argmax(mask))
        repeated = sample["action"][first_pad - 1 :]
        np.testing.assert_allclose(
            repeated, np.broadcast_to(repeated[0], repeated.shape), atol=1e-6
        )
