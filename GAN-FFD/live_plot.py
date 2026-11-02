"""GAN–FFD progress adapter for LFProp's usual live optimization plot."""

from pathlib import Path

from matplotlib.ticker import MaxNLocator, ScalarFormatter

from LFProp.Optimize.common.plotting import LiveOptimizationPlotter


class GANFFDLivePlotter(LiveOptimizationPlotter):
    def __init__(self, *, search, **kwargs):
        self.search = search
        self.progress = "Warte auf die erste Auswertung"
        self.progress_label = None
        super().__init__(**kwargs)

    def update_candidate(self, event, metadata):
        stage = metadata["optimization_stage"]
        label = {
            "gan": "GAN-Ausgangsgeometrie",
            "ffd": "FFD-Ausgangsgeometrie",
            "gan_projection": "GAN-Projektion",
        }[stage]
        if stage == "ffd" and metadata.get("ffd_baseline_identifier") is not None:
            label = f"FFD-Verformung {metadata['stage_evaluation']}/{self.search['ffd_max_evaluations']}"
        self.progress = (
            f"Generation {metadata.get('stage_generation', '?')}/{self.search['generations']} · "
            f"Blatt {metadata.get('blade_index', '?')}/{self.search['population']} · "
            f"{label} · Auswertung {event.evaluation_number}"
        )
        self.update(event)

    def _refresh(self):
        # Reuse the existing panels and German labels, without plot titles.
        for axis in self.figure.axes:
            axis.set_title("")
        self.figure.subplots_adjust(bottom=0.11)
        self.objective_axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        self.objective_axis.xaxis.set_major_formatter(formatter)
        if self.progress_label is None:
            self.progress_label = self.figure.text(
                0.055, 0.015, self.progress, fontsize=12
            )
        else:
            self.progress_label.set_text(self.progress)
        temporary = self.output_path.with_suffix(".tmp.png")
        try:
            self.figure.savefig(temporary, format="png", dpi=150)
            temporary.replace(self.output_path)
        finally:
            temporary.unlink(missing_ok=True)


def build_live_plotter(config, output):
    settings = config.get("plotting", {})
    if not settings.get("enabled", True):
        return None
    filename = settings.get("filename", "optimization_progress.png")
    if Path(filename).name != filename or Path(filename).suffix.lower() != ".png":
        raise ValueError(
            "plotting.filename must be a PNG filename without directories."
        )
    plotter = GANFFDLivePlotter(
        search=config["search"],
        output_path=Path(output) / filename,
        airfoil_points=settings.get("airfoil_points", 50),
        ref_point=settings.get("ref_point", [0.0, 1.0]),
    )
    print(f"Live optimization plot: {plotter.output_path}", flush=True)
    return plotter
