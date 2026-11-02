import numpy as np
import pytest

from lfprop_lite import Analysis, AnalysisSet, analyze, available_apc, load_apc
from lfprop_lite.api import _geometry


def test_bundled_catalog_is_valid_and_independent():
    names = available_apc()
    assert {"8x6E", "10x7E", "12x6E"} <= set(names)
    for name in names:
        blade = _geometry(load_apc(name))
        assert blade["r"][0] == blade["hub_radius"]
        assert blade["r"][-1] <= blade["tip_radius"]
    blade = load_apc("10X7e")
    expected = blade["chord"].copy()
    blade["chord"][:] = 0
    np.testing.assert_array_equal(load_apc("10x7E")["chord"], expected)
    with pytest.raises(ValueError, match="Unknown APC"):
        load_apc("not-a-model")


@pytest.fixture(scope="module")
def comparison():
    return analyze(load_apc(["10x5E", "10x7E"]), acoustics=False)


def test_single_and_collection_interface(comparison):
    assert isinstance(comparison, AnalysisSet)
    assert isinstance(comparison[0], Analysis)
    assert comparison["10x7E"] is comparison[1]
    assert list(comparison.summary.index) == ["10x5E", "10x7E"]
    assert comparison.sections.index.names[0] == "blade"
    sections = comparison[0].sections
    q = 0.5 * comparison[0].propeller.environment.rho * sections.relative_velocity**2
    np.testing.assert_allclose(
        sections.lift_per_span_N_m, q * sections.chord * sections.lift_coefficient
    )
    np.testing.assert_allclose(sections.section_drag_N, sections.drag_per_span_N_m * sections.dr)
    assert len(analyze([load_apc("8x6E")], acoustics=False)) == 1
    with pytest.raises(ValueError, match="at least one"):
        analyze([])


def test_surface_pressure_uses_operating_conditions(comparison):
    result = comparison[0]
    pressure = result.pressure
    assert result.pressure is pressure
    active = result.propeller.aerodynamic_section_mask
    assert np.all(np.isfinite(pressure.upper_cp[active]))
    assert np.any(pressure.upper_cp[active] != pressure.lower_cp[active])
    for i in np.flatnonzero(active):
        q = 0.5 * result.propeller.environment.rho * result.sections.iloc[i].relative_velocity ** 2
        np.testing.assert_allclose(pressure.pressure_Pa[i], pressure.cp[i] * q)
    assert np.all(np.isnan(pressure.cp[0]))  # exact hub station is not aerodynamic


def test_comparison_plots_have_fields_labels_and_shared_limits(comparison, tmp_path):
    pytest.importorskip("scienceplots")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = comparison.plot_sections()
    assert len(axes[0, 0].lines) == 2
    assert "Angle of attack" in axes[0, 0].get_ylabel()
    for plot in (comparison.plot_pressure, comparison.plot_stress):
        fig, surfaces = plot(full_propeller=True)
        assert len(surfaces) == 2
        for axis in surfaces:
            assert len(axis.collections) == 2
            assert not axis.get_title()
        fig.savefig(tmp_path / f"{plot.__name__}.png")
    plt.close("all")
