"""Regression tests for the SO-101 scene and the scripted expert (no rendering, so fast)."""

import glob
import os

import mujoco
import numpy as np
import pytest

from paris import sim
from paris.training import collect


@pytest.fixture(scope="module")
def model():
    return sim.build_scene(cube_side=collect.CUBE_SIDE)


def test_scene_has_actuators_cameras_and_sites(model):
    assert [model.actuator(i).name for i in range(model.nu)] == list(sim.JOINTS)
    assert {model.camera(i).name for i in range(model.ncam)} >= set(sim.CAMERAS)
    assert model.site("grasp").id >= 0 and model.site("grasp_back").id >= 0
    assert (
        model.opt.impratio == 10.0
    )  # grasping needs a friction cone that resists slip


def test_ik_reaches_targets(model):
    data = mujoco.MjData(model)
    sim.reset(model, data)
    cube = sim.cube_pos(model, data)
    q = sim.state_deg(model, data)
    for offset in ([0, 0, 0.07], [0, 0, 0.0], [0, 0, 0.12]):
        target = cube + np.array(offset)
        q = sim.ik_to_grasp(model, data, target, q)
        assert sim.ik_error(model, data, q, target) < 2e-3  # within 2 mm


def test_gripper_gap_calibration_is_monotonic():
    gaps = [sim.gripper_deg_for_gap(g) for g in (20, 30, 40, 60)]
    assert gaps == sorted(gaps)
    assert sim.gripper_deg_for_gap(sim.GAP_CLOSED_MM) == pytest.approx(0.0, abs=1e-6)


def test_scripted_expert_lifts_the_cube(model):
    """The expert must still pick the cube up: the whole demo pipeline depends on it."""
    data = mujoco.MjData(model)
    held = 0
    positions = [(0.20, 0.0), (0.22, 0.02), (0.23, -0.02)]
    for cube_xy in positions:
        sim.reset(model, data)
        adr = model.jnt_qposadr[model.body("cube").jntadr[0]]
        data.qpos[adr : adr + 3] = [cube_xy[0], cube_xy[1], collect.CUBE_SIDE / 2]
        data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(model, data)

        plan = collect.plan(model, data, sim.cube_pos(model, data))
        assert plan is not None, f"cube at {cube_xy} planned as unreachable"
        q = sim.state_deg(model, data)
        for (_, _, steps), q_target in zip(collect.PHASES, plan, strict=True):
            for step in range(steps):
                sim.apply_action(model, data, q + (q_target - q) * (step + 1) / steps)
            q = q_target
        held += sim.cube_pos(model, data)[2] > collect.LIFT_SUCCESS_Z
    assert (
        held >= 2
    ), f"expert lifted the cube in only {held}/{len(positions)} placements"


def test_rollout_runs_and_reports_the_cube(model):
    """`sim.rollout` drives any callable policy and reports the outcome."""
    data = mujoco.MjData(model)
    sim.reset(model, data)
    sim.place_cube(model, data, (0.22, 0.0), collect.CUBE_SIDE)
    assert sim.cube_pos(model, data)[2] == pytest.approx(
        collect.CUBE_SIDE / 2, abs=1e-6
    )

    chunk = np.tile(np.asarray(sim.HOME_DEG, dtype=np.float32), (8, 1))  # hold still
    calls = []

    def hold_still(images, state_deg, key):
        calls.append((len(images), state_deg.shape))
        return chunk

    with mujoco.Renderer(model, height=64, width=64) as renderer:
        out = sim.rollout(model, data, renderer, hold_still, chunks=2, execute=4)

    assert len(calls) == 2 and calls[0] == (len(sim.CAMERAS), (len(sim.JOINTS),))
    assert out["actions"].shape == (8, len(sim.JOINTS))
    assert out["frames"].shape == (8, 64, 64 * len(sim.CAMERAS), 3)
    assert not out["success"] and out["cube_z"] < sim.LIFT_SUCCESS_Z


@pytest.mark.skipif(
    not os.path.isdir("data/so101_pick"), reason="no collected demos on disk"
)
def test_recorded_actions_replay_into_a_lift(model):
    """Replaying a demo's actions must still lift the cube.

    This separates "the policy is bad" from "the sim/control path drifted": if a recorded
    action sequence stops reproducing, evaluation numbers mean nothing.
    """
    data = mujoco.MjData(model)
    lifted = 0
    paths = sorted(glob.glob("data/so101_pick/episode_*.npz"))[:5]
    for path in paths:
        with np.load(path) as blob:
            actions, cube_xy = blob["action"], blob["cube_xy"]
        sim.reset(model, data)
        sim.place_cube(model, data, cube_xy, collect.CUBE_SIDE)
        for action in actions:
            sim.apply_action(model, data, action)
        lifted += sim.cube_pos(model, data)[2] > sim.LIFT_SUCCESS_Z
    assert (
        lifted >= len(paths) - 1
    ), f"only {lifted}/{len(paths)} replays lifted the cube"
