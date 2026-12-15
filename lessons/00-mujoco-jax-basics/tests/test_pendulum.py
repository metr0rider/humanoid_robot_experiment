"""Tests of lesson 00 (see the "Tests" part of README.md).

Quick tests run on the CPU in seconds. Tests marked "heavy" compile MJX on the
GPU; run them with: python -m pytest -m heavy
"""

import math

import numpy as np
import pytest

import pendulum


@pytest.fixture(scope="module")
def model():
    return pendulum.load_model()


def test_model_has_the_expected_sizes(model):
    assert (model.nbody, model.njnt, model.nv, model.ngeom) == (3, 1, 1, 3)
    assert model.opt.timestep == 0.002


def test_masses_come_from_volume_and_density(model):
    dims = pendulum.pendulum_dimensions(model)
    # A sphere of radius 7 cm and density 1000 kg/m³.
    assert dims["ball_mass"] == pytest.approx(4 / 3 * math.pi * 0.07**3 * 1000)
    assert dims["length"] == pytest.approx(0.5)


@pytest.mark.parametrize("amplitude", [0.05, 0.6])
def test_simulated_period_matches_the_computed_one(model, amplitude):
    times, angles = pendulum.simulate_cpu(model, amplitude, seconds=10.0)
    simulated = pendulum.measured_period(times, angles)
    computed = pendulum.theoretical_period(**pendulum.pendulum_dimensions(model), amplitude=amplitude)
    assert simulated == pytest.approx(computed, rel=0.02)


def test_large_swings_are_slower(model):
    small = pendulum.measured_period(*pendulum.simulate_cpu(model, 0.05, seconds=10.0))
    large = pendulum.measured_period(*pendulum.simulate_cpu(model, 1.0, seconds=10.0))
    assert large > small


def test_missing_model_gives_a_clear_message(tmp_path):
    missing = tmp_path / "pendulum.xml"
    with pytest.raises(SystemExit) as stop:
        pendulum.load_model(missing)
    assert f"Model file not found: {missing}" in str(stop.value)


def test_invalid_model_gives_a_clear_message(tmp_path):
    broken = tmp_path / "broken.xml"
    broken.write_text("<mujoco><worldbody><body></mujoco>")
    with pytest.raises(SystemExit) as stop:
        pendulum.load_model(broken)
    assert f"Could not load the model {broken}" in str(stop.value)


@pytest.mark.heavy
def test_mjx_on_the_gpu_follows_native_mujoco(model):
    times, native = pendulum.simulate_cpu(model, 0.6, seconds=5.0)
    on_gpu = pendulum.mjx_trajectory(model, 0.6, len(times))
    assert np.abs(native - on_gpu).max() < 1e-5


@pytest.mark.heavy
def test_a_batch_gives_one_result_per_start_angle(model):
    import jax.numpy as jnp

    rollout = pendulum.make_batch_rollout(model, steps=500)
    start_angles = jnp.linspace(0.2, 1.0, 8)
    final = np.asarray(rollout(start_angles))
    assert final.shape == (8,)
    assert len(np.unique(final.round(6))) == 8
    # The first pendulum of the batch moves exactly like one simulated alone.
    _, alone = pendulum.simulate_cpu(model, 0.2, seconds=1.0)
    assert final[0] == pytest.approx(alone[-1], abs=1e-5)
