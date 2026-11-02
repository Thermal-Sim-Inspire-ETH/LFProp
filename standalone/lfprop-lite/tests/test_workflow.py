"""Exercise the public workflow using real numerical models."""

import pickle
import sys

import numpy as np
import pytest

from lfprop_lite import (
    analyze,
    analyze_many,
    generate,
    load_blades,
    save_blades,
)


@pytest.fixture(scope="module")
def blade():
    return generate(n_sections=8)


def test_physics_and_acoustic_energy_sum(blade):
    result = analyze(
        blade, samples_per_revolution=32, revolutions=1, observers=[[1, 0, -1], [0, 0, -1]]
    )
    s = result.summary
    assert s["thrust_N"] > 0
    assert s["power_W"] > 0
    assert s["max_stress_Pa"] > 0
    assert s["mass_kg"] > 0
    np.testing.assert_allclose(
        s["power_W"],
        s["torque_Nm"] * s["rpm"] * 2 * np.pi / 60,
    )
    noise = result.noise
    np.testing.assert_allclose(
        10 ** (noise.total_dBA / 10),
        10 ** (noise.tonal_dBA / 10) + 10 ** (noise.broadband_dBA / 10),
        rtol=3e-6,
    )
    assert len(result.sections) == len(blade["r"])
    assert not any(name == "LFProp" or name.startswith("LFProp.") for name in sys.modules)


def test_pickle_single_list_and_batch(blade, tmp_path):
    blade["metadata"] = {"source": "test"}
    target = tmp_path / "blades.pkl"
    save_blades([blade, blade], target)
    restored = load_blades(target)
    assert restored[0]["metadata"] == blade["metadata"]
    np.testing.assert_array_equal(restored[0]["chord"], blade["chord"])
    table = analyze_many(restored, acoustics=False)
    np.testing.assert_allclose(table.iloc[0], table.iloc[1])
    with target.open("wb") as handle:
        pickle.dump(blade, handle)
    assert len(load_blades(target)) == 1


def test_input_validation_and_indexed_failure(blade):
    broken = {**blade, "chord": np.zeros_like(blade["chord"])}
    with pytest.raises(RuntimeError, match="blade 1"):
        analyze_many([blade, broken], acoustics=False)
    with pytest.raises(ValueError, match="observers"):
        analyze(blade, observers=[[0, 0, 0]])
