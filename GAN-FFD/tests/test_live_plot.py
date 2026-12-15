import pickle
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_plot import build_live_plotter

from LFProp.Optimize.common.problem import CandidateEvaluation


def test_live_plot_reuses_panels_and_retains_both_stages(tmp_path):
    config = dict(
        search=dict(generations=20, population=20, ffd_max_evaluations=10),
        plotting=dict(enabled=True, airfoil_points=12),
    )
    plotter = build_live_plotter(config, tmp_path)
    with (Path(__file__).resolve().parents[2] / "Data/APC Dicts/10x7E.pkl").open("rb") as stream:
        geometry = pickle.load(stream)
    event = CandidateEvaluation(
        geometry=geometry,
        rpm=7000.0,
        tip_radius=0.127,
        figure_of_merit=1.1,
        acoustic_intensity=0.9,
        thrust=8.0,
        max_stress=50.0,
        von_mises_stress=None,
        feasible=True,
        violates_thrust=False,
        violates_stress=False,
        error=None,
        run_index=1,
        generation=2,
        evaluation_number=1,
        batch_index=1,
        batch_size=1,
        objectives_are_relative=True,
    )
    try:
        plotter.update_candidate(
            event, dict(optimization_stage="gan", stage_generation=2, blade_index=7)
        )
        plotter.update_candidate(
            replace(event, evaluation_number=2, figure_of_merit=1.2),
            dict(
                optimization_stage="ffd",
                stage_generation=2,
                blade_index=7,
                stage_evaluation=3,
                ffd_baseline_identifier=0,
            ),
        )
        assert len(plotter.events) == 2
        assert "Generation 2/20" in plotter.progress_label.get_text()
        assert "Blatt 7/20" in plotter.progress_label.get_text()
        assert "FFD-Verformung 3/10" in plotter.progress_label.get_text()
        assert all(not axis.get_title() for axis in plotter.figure.axes)
        assert plotter.output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert not plotter.output_path.with_suffix(".tmp.png").exists()
    finally:
        plotter.close()


def test_plot_disabled_creates_no_files(tmp_path):
    assert build_live_plotter(dict(plotting=dict(enabled=False)), tmp_path) is None
    assert not list(tmp_path.iterdir())
