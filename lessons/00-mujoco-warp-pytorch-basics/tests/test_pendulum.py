"""Tests of lesson 00 (see the "Tests" part of README.md).

Quick tests run in seconds. Tests marked "heavy" run MuJoCo Warp on the GPU;
run them with: python -m pytest -m heavy

Each test checks one promise of the lesson. pytest finds the functions whose
name starts with test_, runs them, and reports those whose assert fails.
"""

import math

import numpy as np
import pytest

import pendulum


# A fixture prepares something that tests need. A test asks for it by naming
# it as an argument (def test_...(model)). scope="module" builds it once for
# the whole file, instead of reloading the model for every test.
@pytest.fixture(scope="module")
def model():
    return pendulum.load_model()


# --- Quick tests: native MuJoCo on the CPU, and the error messages ----------


def test_model_has_the_expected_sizes(model):
    # 3 bodies (world, bar, ball), 1 joint, 1 degree of freedom, 3 geoms:
    # what step 1 prints. Fails if someone changes pendulum.xml by mistake.
    assert (model.nbody, model.njnt, model.nv, model.ngeom) == (3, 1, 1, 3)
    assert model.opt.timestep == 0.002


def test_masses_come_from_volume_and_density(model):
    dims = pendulum.pendulum_dimensions(model)
    # A sphere of radius 7 cm and density 1000 kg/m³.
    assert dims["ball_mass"] == pytest.approx(4 / 3 * math.pi * 0.07**3 * 1000)
    assert dims["length"] == pytest.approx(0.5)


# parametrize runs the same test twice: a tiny swing and the swing of step 2.
@pytest.mark.parametrize("amplitude", [0.05, 0.6])
def test_simulated_period_matches_the_computed_one(model, amplitude):
    # The heart of step 2: simulation and theory agree within 2 %.
    times, angles = pendulum.simulate_cpu(model, amplitude, seconds=10.0)
    simulated = pendulum.measured_period(times, angles)
    computed = pendulum.theoretical_period(**pendulum.pendulum_dimensions(model), amplitude=amplitude)
    assert simulated == pytest.approx(computed, rel=0.02)


def test_large_swings_are_slower(model):
    # A known fact of physics, which the simulation must show too.
    small = pendulum.measured_period(*pendulum.simulate_cpu(model, 0.05, seconds=10.0))
    large = pendulum.measured_period(*pendulum.simulate_cpu(model, 1.0, seconds=10.0))
    assert large > small


# tmp_path is a fixture of pytest itself: an empty temporary folder.
def test_missing_model_gives_a_clear_message(tmp_path):
    missing = tmp_path / "pendulum.xml"
    # pytest.raises passes only if the code inside stops with SystemExit
    # (what sys.exit raises); `stop` keeps it to check the message.
    with pytest.raises(SystemExit) as stop:
        pendulum.load_model(missing)
    assert f"Model file not found: {missing}" in str(stop.value)


def test_invalid_model_gives_a_clear_message(tmp_path):
    broken = tmp_path / "broken.xml"
    broken.write_text("<mujoco><worldbody><body></mujoco>")  # tags not closed: invalid XML
    with pytest.raises(SystemExit) as stop:
        pendulum.load_model(broken)
    assert f"Could not load the model {broken}" in str(stop.value)


def test_no_gpu_gives_a_clear_message(monkeypatch):
    import torch

    # monkeypatch replaces a function for the duration of this test only:
    # PyTorch now answers "no GPU", even on a computer that has one.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as stop:
        pendulum.start_gpu()
    assert "python check_setup.py" in str(stop.value)


# --- Heavy tests: MuJoCo Warp on the GPU -----------------------------------
# Marked "heavy" (pytest.ini): they need a CUDA GPU and take longer, so a plain
# "python -m pytest" leaves them out.


# Prepares the GPU once for the heavy tests; they ask for it by naming `gpu`.
@pytest.fixture(scope="module")
def gpu():
    return pendulum.start_gpu()


@pytest.mark.heavy
def test_mujoco_warp_on_the_gpu_follows_native_mujoco(model, gpu):
    times, native = pendulum.simulate_cpu(model, 0.6, seconds=5.0)
    on_gpu = pendulum.warp_trajectory(model, 0.6, len(times))
    # Step 4: at every step, less than 1e-5 rad between the two engines
    # (measured: about 7e-7; MuJoCo Warp computes with 32-bit numbers).
    assert np.abs(native - on_gpu).max() < 1e-5


@pytest.mark.heavy
def test_a_batch_gives_one_result_per_start_angle(model, gpu):
    import torch

    warp_model, data, angles = pendulum.warp_batch(model, torch.linspace(0.2, 1.0, 8, device="cuda"))
    graph = pendulum.record_step(warp_model, data)  # takes one step
    pendulum.replay(graph, 499)  # 500 steps in all, 1 s
    final = angles.cpu().numpy()
    assert final.shape == (8,)  # one angle per pendulum
    # 8 different start angles must give 8 different final angles: the
    # pendulums of a batch are really simulated each on its own.
    assert len(np.unique(final.round(6))) == 8
    # The first pendulum of the batch moves exactly like one simulated alone.
    _, alone = pendulum.simulate_cpu(model, 0.2, seconds=1.0)
    assert final[0] == pytest.approx(alone[-1], abs=1e-5)


@pytest.mark.heavy
def test_pytorch_sees_mujoco_warp_memory_without_copy(model, gpu):
    import mujoco_warp as mjw
    import torch
    import warp as wp

    warp_model, data, angles = pendulum.warp_batch(model, torch.tensor([0.3, 0.6], device="cuda"))
    # Step 6. If warp_batch returned a copy (for example with .clone()),
    # all three checks below would fail.
    assert angles.data_ptr() == data.qpos.ptr  # the same GPU address
    before = angles.clone()
    mjw.step(warp_model, data)
    assert not torch.equal(angles, before)  # the view changed without asking for it
    wp.to_torch(data.qvel)[:, 0] = 5.0  # written by PyTorch...
    assert data.qvel.numpy()[:, 0].tolist() == [5.0, 5.0]  # ...read by Warp
